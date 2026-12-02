using Gridap
using GridapPETSc
using GridapPETSc.PETSC
using PartitionedArrays
using SparseMatricesCSR
using Test
using LinearAlgebra

function set_mumps_options(ksp)
  pc       = Ref{GridapPETSc.PETSC.PC}()
  mumpsmat = Ref{GridapPETSc.PETSC.Mat}()
  @check_error_code GridapPETSc.PETSC.KSPView(ksp[],C_NULL)
  @check_error_code GridapPETSc.PETSC.KSPSetType(ksp[],GridapPETSc.PETSC.KSPPREONLY)
  @check_error_code GridapPETSc.PETSC.KSPGetPC(ksp[],pc)
  @check_error_code GridapPETSc.PETSC.PCSetType(pc[],GridapPETSc.PETSC.PCLU)
  @check_error_code GridapPETSc.PETSC.PCFactorSetMatSolverType(pc[],GridapPETSc.PETSC.MATSOLVERMUMPS)
  @check_error_code GridapPETSc.PETSC.PCFactorSetUpMatSolverType(pc[])
  @check_error_code GridapPETSc.PETSC.PCFactorGetMatrix(pc[],mumpsmat)
  @check_error_code GridapPETSc.PETSC.MatMumpsSetIcntl(mumpsmat[],  4, 1)
  # percentage increase in the estimated working space
  @check_error_code GridapPETSc.PETSC.MatMumpsSetIcntl(mumpsmat[],  14, 1000)
  @check_error_code GridapPETSc.PETSC.MatMumpsSetIcntl(mumpsmat[], 28, 2)
  @check_error_code GridapPETSc.PETSC.MatMumpsSetIcntl(mumpsmat[], 29, 2)
  @check_error_code GridapPETSc.PETSC.MatMumpsSetCntl(mumpsmat[], 3, 1.0e-6)
end

function partitioned_tests(distribute,nparts)
  parts = distribute(LinearIndices((prod(nparts),)))

  ngids = 7
  if length(parts) > 1

    # Block partition (owned gids 1:3, 4:5 and 6:7) with ghosts, as GridapDistributed builds
    # the partitions of its linear systems.
    n_own = map(part -> (3,2,2)[part], parts)
    ghost_gids, ghost_owners = map(parts) do part
      if part == 1
        [5,6], Int32[2,3]
      elseif part == 2
        [7,3,6], Int32[3,1,3]
      elseif part == 3
        [4], Int32[2]
      end
    end |> tuple_of_arrays
    ids_partition = map(union_ghost,variable_partition(n_own,ngids),ghost_gids,ghost_owners)

    I,J,V = map(parts) do part
      if part == 1
        I = [1,2,3,1,3]
        J = [1,2,3,5,6]
        V = [9,9,9,1,1]
      elseif part == 2
        I = [4,5,5,4,5]
        J = [4,5,3,6,7]
        V = [9,9,9,1,1]
      elseif part == 3
        I = [6,7,6]
        J = [6,7,4]
        V = [9,9,1]
      end
      I,J,Float64.(V)
    end |> tuple_of_arrays

  else

    ids_partition = variable_partition(map(part -> ngids, parts),ngids)

    I,J,V = map(parts) do part
      I = [1,2,3,1,3,4,5,5,4,5,6,7,6]
      J = [1,2,3,5,6,4,5,3,6,7,6,7,4]
      V = [9,9,9,1,1,9,9,1,1,1,9,9,1]
      I,J,Float64.(V)
    end |> tuple_of_arrays

  end

  GridapPETSc.Init(args=split("-ksp_type gmres -ksp_converged_reason -ksp_error_if_not_converged true -pc_type jacobi -ksp_rtol 1.0e-12"))

  function test_get_local_vector(v::PVector,x::PETScVector)
    if isa(partition(v),MPIArray)
      map(parts) do part
        lg = GridapPETSc._get_local_ghost_vector(x.vec[])
        @test isa(lg,PETScVector)
        lx = GridapPETSc._get_local_vector(lg)
        if part==1
          @test length(lx)==5
        elseif part==2
          @test length(lx)==5
        elseif part==3
          @test length(lx)==3
        end
        GridapPETSc._restore_local_vector!(lx,lg)
        GridapPETSc.destroy(lg)
      end
    end
  end

  function test_vectors(v::PVector,x::PETScVector,ids)
    PETSC.@check_error_code PETSC.VecView(x.vec[],C_NULL)
    u = PVector(x,ids)
    consistent!(v) |> fetch
    consistent!(u) |> fetch
    map(partition(u),partition(v)) do u,v
      @test u ≈ v
    end
  end

  ids = PRange(ids_partition)
  values = map(partition(ids)) do ids
    println(local_to_global(ids))
    return 10.0*local_to_global(ids)
  end

  v = PVector(values,partition(ids))
  x = convert(PETScVector,v)
  test_get_local_vector(v,x)
  test_vectors(v,x,ids)

  is = PETScIndexSet(ids)
  @test isa(is,PETScIndexSet)
  GridapPETSc.destroy(is)

  if isa(partition(v),MPIArray)
    # Copy v into v1 to circumvent (potentia) aliasing of v and x
    v1 = copy(v)
    fill!(v1,zero(eltype(v)))
    copy!(v1,x)
    consistent!(v1) |> fetch
    test_vectors(v1,x,ids)

    # Copy x into x1 to circumvent (potential) aliasing of v and x
    x1 = copy(x)
    fill!(x1,PetscScalar(0.0))
    copy!(x1,v)
    test_vectors(v,x1,ids)
    GridapPETSc.destroy(x1)
  end

  # Each part only gives entries of its own rows, with columns in its local ids:
  # the data is already assembled, so the matrix keeps rows = cols = ids.
  A = psparse(I,J,V,partition(ids),partition(ids);assembled=true,split_format=false) |> fetch
  display(partition(A))
  A_global = centralize(A)
  map_main(parts) do part
    display(A_global)
  end
  B = convert(PETScMatrix,A)
  PETSC.@check_error_code PETSC.MatView(B.mat[],PETSC.@PETSC_VIEWER_STDOUT_WORLD)

  function solve_system_and_check_solution(A::PSparseMatrix,B::PETScMatrix,v)
    # A) Julia reference solver
    solver = LUSolver()
    ss = symbolic_setup(solver,A)
    ns = numerical_setup(ss,A)
    consistent!(v) |> fetch
    y_ref = pfill(0.0,partition(ids))
    z_ref = pfill(0.0,partition(ids))
    mul!(y_ref,A,v)
    consistent!(y_ref) |> fetch
    z_ref = solve!(z_ref,ns,y_ref)
    consistent!(z_ref) |> fetch

    # B) Petsc Solver, from Julia matrices and vectors
    solver = PETScLinearSolver()
    ss = symbolic_setup(solver,A)
    ns = numerical_setup(ss,A)
    consistent!(v) |> fetch
    y = pfill(0.0,partition(ids))
    z = pfill(0.0,partition(ids))
    mul!(y,A,v)
    consistent!(y) |> fetch
    z = solve!(z,ns,y)
    consistent!(z) |> fetch

    @test norm(y-y_ref) < 1e-5
    @test norm(z-z_ref) < 1e-5
    @test norm(v-z) < 1e-5

    # C) Petsc solver, from PETSc matrices and vectors
    vpetsc = convert(PETScVector,v)
    test_vectors(v,vpetsc,ids)

    ypetsc = convert(PETScVector,y)
    mul!(ypetsc,B,vpetsc)
    test_vectors(y_ref,ypetsc,ids)

    nspetsc = numerical_setup(symbolic_setup(PETScLinearSolver(),B),B)
    zpetsc = PETScVector(0.0,ids)
    zpetsc = solve!(zpetsc,nspetsc,ypetsc)

    test_vectors(y_ref,ypetsc,ids)
    test_vectors(z_ref,zpetsc,ids)
    test_vectors(v,zpetsc,ids)

    GridapPETSc.destroy(ypetsc)
    GridapPETSc.destroy(zpetsc)
  end
  solve_system_and_check_solution(A,B,v)

  # Test that copy! works ok
  LinearAlgebra.fillstored!(B,PetscScalar(0.0))
  copy!(B,A)
  solve_system_and_check_solution(A,B,v)

  GridapPETSc.destroy(B)

  # Split-format local matrices (the PartitionedArrays default)
  A_split = psparse(I,J,V,partition(ids),partition(ids);assembled=true) |> fetch
  @test isa(PartitionedArrays.getany(partition(A_split)),PartitionedArrays.AbstractSplitMatrix)
  B_split = convert(PETScMatrix,A_split)
  solve_system_and_check_solution(A_split,B_split,v)
  LinearAlgebra.fillstored!(B_split,PetscScalar(0.0))
  copy!(B_split,A_split)
  solve_system_and_check_solution(A_split,B_split,v)
  GridapPETSc.destroy(B_split)

  # Sub-assembled matrices are rejected
  A_sub = psparse(I,J,V,partition(ids),partition(ids);assemble=false) |> fetch
  @test !A_sub.assembled
  @test_throws ErrorException convert(PETScMatrix,A_sub)

  GridapPETSc.destroy(x)
  GridapPETSc.Finalize()
end
