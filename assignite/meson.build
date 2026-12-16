py3.extension_module('_assignment_cpp',
  [
    '_assignment_cpp.cpp',
  ],
  include_directories: '_assignment_core',
  dependencies: [pybind11_dep],
  install: true,
  subdir: 'assignite',
)

py3.install_sources(
  [
    '__init__.py',
    '_assignment.py',
    '_qap.py',
  ],
  subdir: 'assignite',
)

subdir('tests')
