extension_args = {
  'include_directories': '_core',
  'dependencies': [pybind11_dep],
  'install': true,
  'subdir': 'assignite',
}

py3.extension_module('_lap_cpp', '_lap_cpp.cpp', kwargs: extension_args)
py3.extension_module('_qap_cpp', '_qap_cpp.cpp', kwargs: extension_args)

py3.install_sources(
  [
    '__init__.py',
    '_lap.py',
    '_qap.py',
  ],
  subdir: 'assignite',
)

subdir('tests')
