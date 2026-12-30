# Changelog

Releases are cut by python-semantic-release from the Conventional Commits on
`main`; each entry below is generated, so edit commit messages, not this file.

<!-- version list -->

## v0.11.0 (2026-12-30)

### Build System

- **deps**: Move to numzyme
  ([`0282a67`](https://github.com/lawrenceberry/modax/commit/0282a677821446549ce7729a86e97c3fa28a4265))

### Breaking Changes

- **deps**: Modax imports numzyme in place of numba_enzyme, and environment variables start with
  NUMZYME_ in place of NUMBA_ENZYME_, so NUMBA_ENZYME_CUDA_CC becomes NUMZYME_CUDA_CC.


## v0.10.0 (2026-12-29)

### Bug Fixes

- Link block kernels for Pascal GPUs
  ([`928989f`](https://github.com/lawrenceberry/modax/commit/928989ff9da0e8ccbeb3c804be99ab11894bb7f1))

- Skip the L2 occupancy cap on Pascal
  ([`c6e1507`](https://github.com/lawrenceberry/modax/commit/c6e15074778ccedfbcae55a9d29fa7fe04cf40b6))

### Documentation

- Say what Pascal and Volta need
  ([`8012465`](https://github.com/lawrenceberry/modax/commit/801246587ea9a9c89c28c6e6bfa4bd2b549600e5))

### Features

- Scale derivative errors by their own size
  ([`b0124bc`](https://github.com/lawrenceberry/modax/commit/b0124bc69fb8c8733557d0d1f126b60957a5937e))


## v0.9.0 (2026-12-26)

### Bug Fixes

- Repeat 2-D error weights under vmap
  ([`8796fdb`](https://github.com/lawrenceberry/modax/commit/8796fdbc1e4018669915584768d99a309ebc7874))

- **hip**: Give the differentiated function a return slot
  ([`ebd7ea6`](https://github.com/lawrenceberry/modax/commit/ebd7ea6fda663c7742bd61fc1c39ea340fec8926))

### Build System

- Leave the vendored files to their authors
  ([`82f865e`](https://github.com/lawrenceberry/modax/commit/82f865e492f8abc7b7391efd530d7b018cdc5a1c))

- Script for the Enzyme toolchain on macOS
  ([`c0c5b3f`](https://github.com/lawrenceberry/modax/commit/c0c5b3feed9a8567056c5ddae7b467d8b7471820))

- **deps**: Require numba-enzyme-cuda 0.5.0
  ([`f9db554`](https://github.com/lawrenceberry/modax/commit/f9db5543c272b6dac753406da8aab5ae6a724c7c))

### Chores

- Vendor numba-cuda-mlir's AST transforms for the CPU target
  ([`4b18e7f`](https://github.com/lawrenceberry/modax/commit/4b18e7f78e0a16097f555035e71d1b4ea99de8e3))

### Documentation

- Describe the CPU target
  ([`7fdcb0e`](https://github.com/lawrenceberry/modax/commit/7fdcb0e9e3bb9b2d02dbef1cd8f2696581140322))

- Describe the CUDA target
  ([`94bac30`](https://github.com/lawrenceberry/modax/commit/94bac30713439b881df121d7c5c72d6bbe1cecda))

- Describe the HIP target
  ([`642b540`](https://github.com/lawrenceberry/modax/commit/642b5406554424810f60bd266d26275b500a13d3))

### Features

- Add cpu and hip extras
  ([`98f07b6`](https://github.com/lawrenceberry/modax/commit/98f07b61a1f615e69ed838d04f155539b060c1de))

- Compile and launch on AMD GPUs
  ([`ac52183`](https://github.com/lawrenceberry/modax/commit/ac521836302feb201961e650eb4cb553c4897366))

- CPU target for modax 0.7.0
  ([`3566d0b`](https://github.com/lawrenceberry/modax/commit/3566d0bf676f3f5dbb7c83235e4e1c4b247b2b40))

- Export the device names as modax.device
  ([`ad53367`](https://github.com/lawrenceberry/modax/commit/ad53367fb05c298942b2f15c3267190afa572a9f))

- **cpu**: Import and run Tsit5 without Enzyme
  ([`609760c`](https://github.com/lawrenceberry/modax/commit/609760cfa065267b5714c915a6ddf5a6f01bcbff))

- **hip**: Single precision on AMD GPUs
  ([`428ada1`](https://github.com/lawrenceberry/modax/commit/428ada102897d3a61982631ff4a77383fb3a1741))

- **sensitivity**: Second order on the CPU target
  ([`21cdb59`](https://github.com/lawrenceberry/modax/commit/21cdb59b2ddcb9b4695bfff00a971d600861de7d))

### Refactoring

- Take all sweeps from numba-enzyme
  ([`15d72a6`](https://github.com/lawrenceberry/modax/commit/15d72a6cc3d48f7f4df73339a3d777fbb09b01c0))

- Take numba-enzyme's forward-only driver
  ([`65d1aff`](https://github.com/lawrenceberry/modax/commit/65d1affc568bb5c848d5886b71943dea7bc4f7e4))

### Testing

- Build the HIP target's kernels
  ([`49c8d56`](https://github.com/lawrenceberry/modax/commit/49c8d56f7007cee329ec0de4e99f92b64efbdc9b))

- Check the CPU target and its Enzyme sweeps
  ([`433671c`](https://github.com/lawrenceberry/modax/commit/433671c9b32b00eb064cb683b147ac574652650f))

- Run the suite on the CPU target
  ([`54da9ff`](https://github.com/lawrenceberry/modax/commit/54da9ff7ad2c2d550166bddd0b848fdbf25f59b6))


## v0.8.0 (2026-12-21)

### Bug Fixes

- **deps**: Bound numba-cuda-mlir and CUDA versions
  ([`e3acf3a`](https://github.com/lawrenceberry/modax/commit/e3acf3a7284c70197463583a131673b12edd3434))

### Features

- **sensitivity**: Add second-order columns
  ([`83465b2`](https://github.com/lawrenceberry/modax/commit/83465b2754d3bbee035820047c3485a91db5f551))


## v0.7.0 (2026-11-28)

### Chores

- **benchmarks**: Rerun modax with a 600 s cap
  ([`8de05a2`](https://github.com/lawrenceberry/modax/commit/8de05a21f52c0ad4157daf40e140351ec9af1ab9))

### Features

- By_forward_mode over independent rows
  ([`8375c66`](https://github.com/lawrenceberry/modax/commit/8375c66dfa2bc0a1ec4f9a2c90a79250b3c9c44f))


## v0.6.0 (2026-11-28)

### Bug Fixes

- Free every kernel cache in clear_caches
  ([`c0c13fe`](https://github.com/lawrenceberry/modax/commit/c0c13fe151fff765b8e3f8206b266b2571d20ae5))

### Chores

- **examples**: Save example plots as PDF
  ([`dc8ce78`](https://github.com/lawrenceberry/modax/commit/dc8ce786514f6a119b517479829fe33858df8734))

### Continuous Integration

- Release from the upstream repository only
  ([`052b1a6`](https://github.com/lawrenceberry/modax/commit/052b1a664aed380ca372fd59aecd598fe26dbeb6))

### Documentation

- Describe save_states
  ([`6ce0294`](https://github.com/lawrenceberry/modax/commit/6ce02947165515c2eb39a8d8bed39c30949f4359))

- Describe the benchmarks more generally
  ([`d435c4c`](https://github.com/lawrenceberry/modax/commit/d435c4c7fafe8669e0f4f70f2914eaa98363e531))

- Describe the one generated kernel
  ([`d3f9c32`](https://github.com/lawrenceberry/modax/commit/d3f9c32e0034270931a3f921f44d6a406f4de231))

### Features

- Add a precision setting, double by default
  ([`c1236bb`](https://github.com/lawrenceberry/modax/commit/c1236bb7b2513ad772fbdd5d78a4eb88de66a665))

- Add node times and end-only saves to Block
  ([`20f531d`](https://github.com/lawrenceberry/modax/commit/20f531ded517a9562daf1b4e3c68b96798934888))

- Compose systems as blocks in one kernel
  ([`9f5fdde`](https://github.com/lawrenceberry/modax/commit/9f5fdde032e394847f8998356a52ceb5a544a9a9))

- Support reverse mode by transposed jacfwd
  ([`7b642fa`](https://github.com/lawrenceberry/modax/commit/7b642fa78389d08c262707f795861226ba7e884b))

- **benchmarks**: Add --exclude to drop cases
  ([`9b619eb`](https://github.com/lawrenceberry/modax/commit/9b619ebebb43316827813455ff98a2fecc3c547f))

### Performance Improvements

- Copy a tuple's elements with literal indices
  ([`1e32ed1`](https://github.com/lawrenceberry/modax/commit/1e32ed1b532333db29acde973da19dd5af28c101))

- Evaluate only the states a save hook reads
  ([`b1615ed`](https://github.com/lawrenceberry/modax/commit/b1615ed734d1ae21c6705d571db3cc9e299687a7))

- Fewer lanes per warp for a small ensemble
  ([`092c530`](https://github.com/lawrenceberry/modax/commit/092c530820805ad9867dbb186f67ecd379c42aa7))

- Flush single-precision denormals at link time
  ([`1f15cd5`](https://github.com/lawrenceberry/modax/commit/1f15cd5471e3e931b15160b0d1fc99f315e0938d))

- Fuse each Rosenbrock stage on request
  ([`15c80cb`](https://github.com/lawrenceberry/modax/commit/15c80cb8a99052093338a6e6ef093454a9ed2226))

- Generate the stage advances with literals
  ([`6b49beb`](https://github.com/lawrenceberry/modax/commit/6b49beba1d1b84176a3d50ca25f34da888e2f518))

- Keep the resident lanes' stacks in L2
  ([`ca53c42`](https://github.com/lawrenceberry/modax/commit/ca53c420d78edf5d8d373dcbc036cc86ea723d32))

- Leave a grid of one wave uncapped
  ([`a62fa74`](https://github.com/lawrenceberry/modax/commit/a62fa7442d7787ddbe0debbd7d9b652c5c9f0f91))

- Link single precision with approximate division
  ([`444b095`](https://github.com/lawrenceberry/modax/commit/444b095f24727a1e9d5dee91bf6b820672b6ed0f))

- Loop over the Rodas5P stages on request
  ([`9c0b1d3`](https://github.com/lawrenceberry/modax/commit/9c0b1d3c304a38505ed4c3264bde81ac0ca44c7a))

- Solve each Rosenbrock stage in its own row
  ([`a4a0ced`](https://github.com/lawrenceberry/modax/commit/a4a0ced6647f48b0466718815ac96a61425eb391))

- Stop zeroing the save hook's output row
  ([`620acd5`](https://github.com/lawrenceberry/modax/commit/620acd54087e0309eab9ed7fd338aa02c6dccf43))

### Refactoring

- Drop dead kernel builder options
  ([`cba205e`](https://github.com/lawrenceberry/modax/commit/cba205e336bb24a3a7b71ce64a1c8433d761e5bf))

- Drop hand-written kernel leftovers
  ([`19b1109`](https://github.com/lawrenceberry/modax/commit/19b110952bcecfe5c400abe8d25448e0ee17075e))

- Drop two compile patch env switches
  ([`6b56ed9`](https://github.com/lawrenceberry/modax/commit/6b56ed90204062e5dbeaaca98059ac56ad350756))

- Share direction folds, drop dead fields
  ([`e6db44d`](https://github.com/lawrenceberry/modax/commit/e6db44dc84ce20d035847bf02026d1ee00407484))

- Unroll with consteval, not generated code
  ([`c0735ea`](https://github.com/lawrenceberry/modax/commit/c0735ea52115612693f25aa62302a989cbbe520e))


## v0.5.0 (2026-11-18)

### Chores

- **benchmarks**: Draw sparse modax lines solid
  ([`58b91e2`](https://github.com/lawrenceberry/modax/commit/58b91e21f7c573c5dfb1bea82081369abe9d5446))

- **benchmarks**: Refresh the VdP gradient timings
  ([`e614f71`](https://github.com/lawrenceberry/modax/commit/e614f71d5c499fd4a867bfa51f26deec6d85645d))

- **benchmarks**: Time modax gradients by jacfwd
  ([`7d04a30`](https://github.com/lawrenceberry/modax/commit/7d04a30ebc6eb5f51e0915d983132df4af2917f7))

### Documentation

- Drop the second-derivatives section
  ([`755d115`](https://github.com/lawrenceberry/modax/commit/755d1153868b98073691fc206be5bc5d08fd664a))

- Explain directional forward sensitivities
  ([`f702288`](https://github.com/lawrenceberry/modax/commit/f702288b22ee25e00415eb9e26ed7b986d1d4f90))

- Merge the hierarchies page into sparsity
  ([`e781ba7`](https://github.com/lawrenceberry/modax/commit/e781ba756b9e97da3f0ab3fe15edfb4a5afb6aa2))

- Update the logo to match jaxogo 0.2.0
  ([`382364d`](https://github.com/lawrenceberry/modax/commit/382364d34f7fe95a24418e18249a0b60a3deb050))

### Features

- Differentiate along tangents in forward mode
  ([`a7bea12`](https://github.com/lawrenceberry/modax/commit/a7bea1257000bc48cd3afc38b70ad162b346a474))

### Breaking Changes

- Reverse mode (grad, value_and_grad, vjp, jacrev, linearize) raises NotImplementedError. Use
  jax.jacfwd, with has_aux for the value.


## v0.4.0 (2026-11-13)

### Documentation

- Fix typos in the params gradient docs
  ([`a19ed77`](https://github.com/lawrenceberry/modax/commit/a19ed77f45062aa4899638f5289868cfe3392f69))

- Update the logo with the narrower M
  ([`7af202d`](https://github.com/lawrenceberry/modax/commit/7af202d8e300da87f6c8952b0d8b4b3e5d8c9241))

### Features

- Differentiable save hooks of quantities
  ([`e53fbf5`](https://github.com/lawrenceberry/modax/commit/e53fbf5b1814aa57579b39e5a1ef0d99abedb619))

- Make modax.solve the only entry point
  ([`202fad6`](https://github.com/lawrenceberry/modax/commit/202fad66c8a33d901b8e8ea71fc0469f6e0738ff))

- Remove the sensitivity argument
  ([`0cd29f8`](https://github.com/lawrenceberry/modax/commit/0cd29f8a442a3f2969d297cc995ebb073c0ee313))

- Take params as a pytree for gradients
  ([`93ccc9e`](https://github.com/lawrenceberry/modax/commit/93ccc9ea8a3c844c9682de828032090c5acae15a))

### Refactoring

- Drop the overload stubs on solve
  ([`93e79ab`](https://github.com/lawrenceberry/modax/commit/93e79ab8589cfe04dd367adcada141c708338785))


## v0.3.0 (2026-11-12)

### Features

- Per-trajectory save times in t_span
  ([`678d384`](https://github.com/lawrenceberry/modax/commit/678d384021bacef96c6b8ac1f805623933cbf9fe))

### Breaking Changes

- Solve and rodas5P.solve drop tf_index and array_rhs. Pass an (N, n_save) t_span for per-trajectory
  end times.


## v0.2.2 (2026-11-11)

### Bug Fixes

- Apply the solve's LU precision to the final block
  ([`28a235e`](https://github.com/lawrenceberry/modax/commit/28a235e0cffb2e950f5536b64238341715bf3c34))


## v0.2.1 (2026-11-11)

### Documentation

- Move the acknowledgements under the citation
  ([`4843d6d`](https://github.com/lawrenceberry/modax/commit/4843d6dae68f55acc00cfc85f61a176fb7cbcdb0))

- Rewrite the docstrings plainly
  ([`766f10f`](https://github.com/lawrenceberry/modax/commit/766f10f3e42702297b60058c8027ba57268dddcc))

### Performance Improvements

- Compile a plain Auto solve once
  ([`ee43847`](https://github.com/lawrenceberry/modax/commit/ee438470e2a381f610d6862428c64a40bcb279fe))

### Refactoring

- Remove duplicated host-side code
  ([`cc9b74c`](https://github.com/lawrenceberry/modax/commit/cc9b74cf4e54d1c531b67b0167f8287ebc679639))


## v0.2.0 (2026-11-11)

### Build System

- Repair uv.lock broken by a merge
  ([`4f7e42e`](https://github.com/lawrenceberry/modax/commit/4f7e42ea2fe82f631f00899b17cb7f8ac6e04034))

### Chores

- Fix the ty errors and E741 failing lint
  ([`43eb759`](https://github.com/lawrenceberry/modax/commit/43eb7592ecbb8be30fc21b13ba2959e6c5f757c3))

### Continuous Integration

- Run type checking as its own workflow
  ([`461387b`](https://github.com/lawrenceberry/modax/commit/461387b487901c96b07e0e47ce3c2bf9055c212d))

### Documentation

- Document only the exported API
  ([`88f6a75`](https://github.com/lawrenceberry/modax/commit/88f6a75e89feb7448c6620d0db71b8324cfe1a1d))

- Drop the theme's top navbar
  ([`6913019`](https://github.com/lawrenceberry/modax/commit/6913019c7d299b32c3bced6c267116622d6b4616))

- Group the methods under API / Methods
  ([`aece2da`](https://github.com/lawrenceberry/modax/commit/aece2dac30584c37a7bfd87fabe52dd30bc87c7b))

- Migrate the site from mkdocs to Sphinx
  ([`3ce88f1`](https://github.com/lawrenceberry/modax/commit/3ce88f15e638419879f91a9dc32f6b385e858cf3))

### Features

- Add Hierarchy.from_sparsity
  ([`54659cd`](https://github.com/lawrenceberry/modax/commit/54659cd004906e024a2b49783c4691add3a5cae3))

- Give modax.solve an explicit signature
  ([`e459cbc`](https://github.com/lawrenceberry/modax/commit/e459cbc5333393a26708ed1c76afcbfcc742dc4c))

### Refactoring

- Import the public API eagerly
  ([`9e8399c`](https://github.com/lawrenceberry/modax/commit/9e8399ca20629ff2fca39fe79f675b975758a7ac))

### Testing

- Skip the hierarchy tests without a GPU
  ([`561888c`](https://github.com/lawrenceberry/modax/commit/561888c6a0050114b37cddcf930ca2376d79c092))


## v0.1.0 (2026-11-11)

### Bug Fixes

- Cap inherited error in controller history
  ([`13afba7`](https://github.com/lawrenceberry/modax/commit/13afba7ad095928d08ff43d0d1fab7d9ed28cf7e))

- Count rejected attempts in Auto's switch
  ([`612ec57`](https://github.com/lawrenceberry/modax/commit/612ec5729efc25661c31b239b4e3162dbcc79edb))

- Damp Tsit5 blocks' inherited error by rates
  ([`a499d4d`](https://github.com/lawrenceberry/modax/commit/a499d4d6ff687a4381de3e3aa5379e14d9ee5ef5))

### Continuous Integration

- Enforce conventional commit messages
  ([`4b7bd95`](https://github.com/lawrenceberry/modax/commit/4b7bd953de70e9513256c061ac67b36f36f719d7))

- Release with python-semantic-release
  ([`b9eb439`](https://github.com/lawrenceberry/modax/commit/b9eb4397fac7f0690c57df9f964444d5e069abe3))

### Features

- Generalise the split to a block hierarchy
  ([`dd254c2`](https://github.com/lawrenceberry/modax/commit/dd254c2f395600ac1ef4ae2962ef9eaf64fb3f81))

- Give each hierarchy block its own method
  ([`307191f`](https://github.com/lawrenceberry/modax/commit/307191f1b9276c101b89147a9b615bcb6bba6ee3))

### Performance Improvements

- Compile each device callee once, not twice
  ([`1dab4e4`](https://github.com/lawrenceberry/modax/commit/1dab4e40a097f0e7e0df00289fc40bc5f6253eeb))

- Seed inherited error as one direction
  ([`3cbca8b`](https://github.com/lawrenceberry/modax/commit/3cbca8b4050f426af8a3ff8f01d0c16872254f15))

- Speed up the hierarchy kernel's step work
  ([`e0e8f95`](https://github.com/lawrenceberry/modax/commit/e0e8f95a972c3a37e5a31de79605f7174dc8bceb))
