cmake_minimum_required(VERSION 3.15)
if(NOT DEFINED ENGINE)
  message(FATAL_ERROR "ENGINE missing")
endif()
# Deliberately non-existent model: conflict must be diagnosed before file/GPU access.
set(values 0 1)
if(NOT WIN32)
  list(APPEND values "")
endif()
foreach(key DS4_PROF DS4_PROF_SYNC)
  foreach(value IN LISTS values)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=DS4_PROF --unset=DS4_PROF_SYNC
                    "DS4_LEGACY_DIAG=1" "${key}=${value}" "${ENGINE}" --model "nonexistent-legacy-diag-model.gguf" --serve
                    RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 15)
    if(NOT rc EQUAL 2 OR NOT err MATCHES "Refusing to load model with conflicting diagnostic" OR NOT err MATCHES "config.json/launch.json")
      message(FATAL_ERROR "Expected fail-fast for ${key}=${value}, got ${rc}: ${err} ${out}")
    endif()
  endforeach()
endforeach()
