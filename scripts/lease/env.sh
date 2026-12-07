# Build/run environment without sudo: .debs unpacked into ~/sysroot (see PROGRESS.md "Chameleon lease")
S=$HOME/sysroot/usr
export PATH=$HOME/venvs/asr/bin:$HOME/.local/bin:$S/bin:$PATH
export CPATH=$S/include:$S/include/x86_64-linux-gnu
export LIBRARY_PATH=$S/lib/x86_64-linux-gnu:$S/lib/gcc/x86_64-linux-gnu/11
export LD_LIBRARY_PATH=$S/lib/x86_64-linux-gnu:$S/lib/x86_64-linux-gnu/openblas-pthread
export CMAKE_PREFIX_PATH=$S CMAKE_ROOT=$S/share/cmake-3.22 BOOST_ROOT=$S CMAKE_POLICY_VERSION_MINIMUM=3.5

export SYSROOT=$HOME/sysroot
