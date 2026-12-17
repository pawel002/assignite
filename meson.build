project(
  'assignite',
  'cpp',
  version: '0.1.1',
  license: 'MIT',
  meson_version: '>= 1.5.0',
  default_options: [
    'buildtype=debugoptimized',
    'b_ndebug=if-release',
    'cpp_std=c++17',
  ],
)

py3 = import('python').find_installation(pure: false)

pybind11_dep = dependency('pybind11', version: '>=2.13.2')

subdir('assignite')

if get_option('benchmark_kernels')
  py3.extension_module(
    '_benchmark_cpp', 'benchmarks/native.cpp',
    include_directories: 'assignite/_core',
    dependencies: pybind11_dep,
    install: true,
    subdir: 'assignite',
  )
endif
