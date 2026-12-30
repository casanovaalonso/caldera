# Resolve on every configure so changing the target list cannot leave a stale AUTO choice.
function(basalt_h64_mode out)
  set(mode "${BASALT_H64_DECODE}")
  if(mode STREQUAL "AUTO")
    if(BASALT_H64_TABLE AND BASALT_BACKEND STREQUAL "HIP" AND CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1201")
      set(mode 4)
    else()
      set(mode 0)
    endif()
  endif()
  set(${out} "${mode}" PARENT_SCOPE)
endfunction()

# The normalized split transform is verified only for this reader and target.
function(basalt_h64_exact_supported out)
  basalt_h64_mode(mode)
  if(BASALT_H64_TABLE AND BASALT_BACKEND STREQUAL "HIP" AND
     CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1201" AND mode STREQUAL "4")
    set(${out} TRUE PARENT_SCOPE)
  else()
    set(${out} FALSE PARENT_SCOPE)
  endif()
endfunction()
