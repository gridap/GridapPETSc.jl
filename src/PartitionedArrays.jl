
# Support for PartitionedArrays

# Layout requirements of the PA <-> PETSc conversions.
#
# PETSc distributes vectors and matrices in contiguous blocks of global ids, in rank order, and
# the ghosted vectors created with `VecCreateGhostWithArray` alias a local array laid out as
# [owned values; ghost values]. PartitionedArrays index partitions satisfy this when the
# predicates below hold. They only use the local index partition (no communication), and are
# only evaluated within `@check`. Block partitions (the default in GridapDistributed) satisfy
# both by construction.

# The owned global ids form a single contiguous, increasing block.
function _is_blocked_partition(ids)
  n_own = own_length(ids)
  iszero(n_own) && return true
  oid_to_gid = own_to_global(ids)
  first_gid = first(oid_to_gid)
  oid_to_gid == first_gid:(first_gid+n_own-1)
end
_is_blocked_partition(ids::PartitionedArrays.LocalIndicesInBlockPartition) = true

# The local numbering is the owned ids first, then the ghost ids, each in their own order.
# (`local_permutation` is the range `1:n_local` for block partitions and `OwnAndGhostIndices`.)
_is_own_first(ids) = local_permutation(ids) == 1:local_length(ids)

_is_petsc_compatible(ids) = _is_blocked_partition(ids) && _is_own_first(ids)

const _PETSC_VECTOR_LAYOUT_MSG = """
  Unsupported partition for PETSc vectors: the owned ids must be numbered locally first
  (then the ghosts), and their global ids must be one contiguous block.
  FE-space free-value vectors do not satisfy this; use a vector on the rows or the columns of
  the system matrix instead (e.g. `allocate_in_range(A)` / `allocate_in_domain(A)`)."""

const _PETSC_MATRIX_LAYOUT_MSG = """
  Unsupported partition for PETSc matrices: the owned rows must be numbered locally first,
  and the owned rows/cols must have contiguous global ids."""

const _PETSC_ASSEMBLED_MSG = """
  PETSc conversion needs an assembled PSparseMatrix (`assembled=true`).
  Sub-assembled matrices (GridapDistributed `SubAssembled()`, `psparse(...;assemble=false)`)
  are not supported: use `Assembled()` / `LocallyAssembled()`, or `assemble(A)`."""

Base.convert(::Type{PETScVector},v::PVector) = _petsc_vector(v)

function _petsc_vector(v::PVector)
  values = partition(v)
  _petsc_vector(v,values)
end

function _petsc_vector(v::PVector,::DebugArray)
  gid_to_value = zeros(eltype(v),length(v))

  rows = axes(v,1)
  values = partition(v)
  map(values,partition(rows)) do values,rows
    @check _is_petsc_compatible(rows) _PETSC_VECTOR_LAYOUT_MSG # to be consistent with MPI
    oid_to_gid = own_to_global(rows)
    oid_to_value = view(values,own_to_local(rows))
    gid_to_value[oid_to_gid] = oid_to_value
  end
  PETScVector(gid_to_value)
end

function _petsc_vector(v::PVector,::MPIArray)
  rows = axes(v,1)
  values = partition(v)
  comm = values.comm

  w = PETScVector(comm)
  N = length(rows)

  map(values,partition(rows)) do lid_to_value, rows
    @check _is_petsc_compatible(rows) _PETSC_VECTOR_LAYOUT_MSG
    n_owned = own_length(rows)
    n_ghost = ghost_length(rows)
    array   = convert(Vector{PetscScalar},lid_to_value)
    ghost   = convert(Vector{PetscInt},ghost_to_global(rows)) .- PetscInt(1)
    w.ownership = (array,ghost)
    @check_error_code PETSC.VecCreateGhostWithArray(comm,n_owned,N,n_ghost,ghost,array,w.vec)
    @check_error_code PETSC.VecSetOption(w.vec[],PETSC.VEC_IGNORE_NEGATIVE_INDICES,PETSC.PETSC_TRUE)
    Init(w)
  end
  return w
end

function PETScVector(a::PetscScalar,ax::PRange)
  rows = partition(ax)
  convert(PETScVector,pfill(a,rows))
end

function PartitionedArrays.PVector(v::PETScVector,ids::PRange)
  rows = partition(ids)
  PVector(v,ids,rows)
end

function PartitionedArrays.PVector(v::PETScVector,ids::PRange,::DebugArray)
  @assert length(v) == length(ids)
  ni = length(v)
  ix = collect(PetscInt,0:(ni-1))
  y  = zeros(PetscScalar,ni)
  @check_error_code PETSC.VecGetValues(v.vec[],ni,ix,y)
  values = map(partition(ids)) do ids
    oid_to_gid = own_to_global(ids)
    oid_to_lid = own_to_local(ids)
    z = zeros(PetscScalar,local_length(ids))
    z[oid_to_lid] .= y[oid_to_gid]
    z
  end
  return PVector(values,partition(ids))
end

function PartitionedArrays.PVector(v::PETScVector,ids::PRange,::MPIArray)
  # TODO a way to avoid duplicating memory?
  values = map(partition(ids)) do ids
    ni = local_length(ids)
    ix = fill(PetscInt(-1),ni)
    y  = zeros(PetscScalar,ni)
    u  = PetscInt(1)
    oid_to_lid = own_to_local(ids)
    lid_to_gid = local_to_global(ids)
    for oid in 1:own_length(ids)
      lid = oid_to_lid[oid]
      gid = lid_to_gid[lid]
      ix[lid] = gid - u
    end
    @check_error_code PETSC.VecGetValues(v.vec[],ni,ix,y)
    y
  end
  return PVector(values,partition(ids))
end

function _copy!(a::PVector{T,<:DebugArray},b::Vec) where T
  ni = length(a)
  ix = collect(PetscInt,0:(ni-1))
  y  = zeros(PetscScalar,ni)
  @check_error_code PETSC.VecGetValues(b,ni,ix,y)

  rows = axes(a,1)
  values = partition(a)
  map(partition(rows),values) do rows,values
    oid_to_gid = own_to_global(rows)
    oid_to_lid = own_to_local(rows)
    values[oid_to_lid] .= y[oid_to_gid]
  end
  return a
end

function _copy!(a::Vec,b::PVector{T,<:DebugArray}) where T
  ni = length(b)
  ix = collect(PetscInt,0:(ni-1))
  y  = zeros(PetscScalar,ni)

  rows = axes(b,1)
  values = partition(b)
  map(partition(rows),values) do rows,values
    oid_to_gid = own_to_global(rows)
    oid_to_lid = own_to_local(rows)
    y[oid_to_gid] .= values[oid_to_lid]
  end
  @check_error_code PETSC.VecSetValues(a,ni,ix,y,PETSC.INSERT_VALUES)
  return a
end

function _copy!(pvec::PVector{T,<:MPIArray},petscvec::Vec) where T
  rows = axes(pvec,1)
  map(own_values(pvec),partition(rows)) do values, indices
    @check _is_blocked_partition(indices) _PETSC_VECTOR_LAYOUT_MSG
    lg = _get_local_ghost_vector(petscvec)
    if (isa(lg,PETScVector)) # A) petsc_vec is a ghosted vector
      # Only copying owned DoFs. This should be followed by
      # an exchange if the ghost DoFs of pvec are to be consumed.
      # We are assuming here that the layout of pvec and petsvec
      # are compatible. We do not have any information about the
      # layout of petscvec to check this out. We decided NOT to
      # convert petscvec into a PVector to avoid extra memory allocation
      # and copies.
      lx = _get_local_vector_read(lg)
      values .= lx[1:own_length(indices)]
      _restore_local_vector!(lx,lg)
      _restore_local_ghost_vector!(lg)
    else                    # B) petsc_vec is NOT a ghosted vector
      # @assert length(lg)==length(values)
      # values .= lg
      # _restore_local_vector!(petscvec,lg)

      # If am not wrong, the code should never enter here. At least
      # given how it is being leveraged at present from GridapPETsc.
      # If in the future we need this case, the commented lines of
      # code above could serve the purpose (not tested).
      @notimplemented
    end
  end
  return pvec
end

function _copy!(petscvec::Vec,pvec::PVector{T,<:MPIArray}) where T
  rows = axes(pvec,1)
  map(own_values(pvec),partition(rows)) do values, indices
    @check _is_blocked_partition(indices) _PETSC_VECTOR_LAYOUT_MSG
    lg = _get_local_ghost_vector(petscvec)
    if (isa(lg,PETScVector)) # A) petscvec is a ghosted vector
      lx=_get_local_vector(lg)
      # Only copying owned DoFs. This should be followed by
      # an exchange if the ghost DoFs of petscvec are to be consumed.
      # We are assuming here that the layout of pvec and petsvec
      # are compatible. We do not have any information about the
      # layout of petscvec to check this out.
      lx[1:own_length(indices)] .= values
      _restore_local_vector!(lx,lg)
      _restore_local_ghost_vector!(lg)
    else                     # B) petscvec is NOT a ghosted vector
    #  @assert length(lg)==length(values)
    #  lg .= values
    #  restore_local_vector!(lg,petscvec)
    # See comment in the function copy! right above
    @notimplemented
    end
  end
  return petscvec
end

Base.convert(::Type{PETScMatrix},a::PSparseMatrix) = _petsc_matrix(a)

function _petsc_matrix(a::PSparseMatrix)
  values = partition(a)
  _petsc_matrix(a,values)
end

# Checks shared by all the PSparseMatrix -> PETSc conversions (DebugArray checks are the same
# as the MPI ones, to be consistent with MPI).
function _petsc_check_matrix(a::PSparseMatrix)
  @notimplementedif !a.assembled _PETSC_ASSEMBLED_MSG
  rows, cols = axes(a)
  map(partition(rows),partition(cols)) do rows,cols
    @check _is_petsc_compatible(rows) _PETSC_MATRIX_LAYOUT_MSG
    @check _is_blocked_partition(cols) _PETSC_MATRIX_LAYOUT_MSG
  end
  nothing
end

function _petsc_matrix(a::PSparseMatrix,::DebugArray)
  _petsc_check_matrix(a)
  A = centralize(a) # Global matrix (in global numbering), assembled in every part
  convert(PETScMatrix,A)
end

function _petsc_matrix(a::PSparseMatrix,::MPIArray)
  _petsc_check_matrix(a)
  rows, cols = axes(a)
  values = partition(a)
  comm = values.comm # Not sure about this
  b = PETScMatrix(comm)
  M = length(rows)
  N = length(cols)
  map(values,partition(rows),partition(cols)) do values,rows,cols
    m = own_length(rows)
    n = own_length(cols)
    i, j, v = _petsc_local_matrix_entries(values,rows,cols)

    @check_error_code PETSC.MatCreateMPIAIJWithArrays(comm,m,n,M,N,i,j,v,b.mat)
    @check_error_code PETSC.MatAssemblyBegin(b.mat[],PETSC.MAT_FINAL_ASSEMBLY)
    @check_error_code PETSC.MatAssemblyEnd(b.mat[],PETSC.MAT_FINAL_ASSEMBLY)
    Init(b)
  end
  return b
end

# Entries of the own rows of a local matrix, as a 0-based CSR (`i`, `v`) with 0-based global
# column ids (`j`). Rows are the own rows, in own order (i.e., in increasing global id).
function _petsc_local_matrix_entries(mat::SparseMatrixCSR{B,PetscScalar,PetscInt},rows,cols) where B
  @check _is_petsc_compatible(rows) _PETSC_MATRIX_LAYOUT_MSG
  @check isone(B) || iszero(B) "Only 0/1-indexed CSR matrices supported"
  u = PetscInt(1)

  m = own_length(rows)
  i = mat.rowptr[1:m+1]
  isone(B) && (i .-= u)

  n_nz = i[end]
  cols_l2g = local_to_global(cols)
  if iszero(B)
    j = [cols_l2g[j + u] - u for j in view(mat.colval,1:n_nz)]
  else
    j = [cols_l2g[j] - u for j in view(mat.colval,1:n_nz)]
  end
  v = mat.nzval[1:n_nz]

  return i, j, v
end

# Any other local matrix (CSC, CSR with other types, PartitionedArrays' split format, ...) is
# converted to CSR first. For split-format matrices this needs a sparse `convert` method:
# GridapDistributed provides one (to be moved to PartitionedArrays); otherwise
# SparseMatricesCSR's generic (dense) fallback is used, which is correct but O(m*n).
function _petsc_local_matrix_entries(mat,rows,cols)
  csr = convert(SparseMatrixCSR{0,PetscScalar,PetscInt},mat)
  return _petsc_local_matrix_entries(csr,rows,cols)
end

# Insert the own rows of `mat` into `petscmat`, with global ids. Same for DebugArray (`petscmat`
# is the sequential global matrix) and MPI (`petscmat` is distributed as `mat`).
_copy!(petscmat::Mat,mat::PSparseMatrix{T,<:DebugArray}) where T = _petsc_copy_own_rows!(petscmat,mat)
_copy!(petscmat::Mat,mat::PSparseMatrix{T,<:MPIArray}) where T = _petsc_copy_own_rows!(petscmat,mat)

function _petsc_copy_own_rows!(petscmat::Mat,mat::PSparseMatrix)
  _petsc_check_matrix(mat)
  rows, cols = axes(mat)
  values = partition(mat)
  map(values,partition(rows),partition(cols)) do values, rows, cols
    ia, ja, a = _petsc_local_matrix_entries(values,rows,cols)
    rows_own_to_global = own_to_global(rows)
    petsc_row = Vector{PetscInt}(undef,1)
    for (own_row,gid) in enumerate(rows_own_to_global)
      petsc_row[1] = PetscInt(gid-1)
      range = (ia[own_row]+1):ia[own_row+1]
      @check_error_code PETSC.MatSetValues(petscmat.ptr,
                                           PetscInt(1),
                                           petsc_row,
                                           PetscInt(length(range)),
                                           view(ja,range),
                                           view(a,range),
                                           PETSC.INSERT_VALUES)
    end
  end
  @check_error_code PETSC.MatAssemblyBegin(petscmat.ptr, PETSC.MAT_FINAL_ASSEMBLY)
  @check_error_code PETSC.MatAssemblyEnd(petscmat.ptr, PETSC.MAT_FINAL_ASSEMBLY)
end

_copy!(::PSparseMatrix{T,<:DebugArray},::Mat) where T = @notimplemented
_copy!(::PSparseMatrix{T,<:MPIArray},::Mat) where T = @notimplemented
