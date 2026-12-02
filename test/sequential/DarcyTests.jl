module DarcyTests
include("../DarcyTests.jl")
nparts = (2,2)
with_debug() do distribute
  main(distribute,nparts)
end
end # module
