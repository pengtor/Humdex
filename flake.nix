{
  description = "music-search-engine dev shell";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  # The ROCm shell uses nixos-25.11, the same channel as
  # ~/rocm-flake-reference.nix, because torchWithRocm there is cached in
  # cache.nixos.org (the unstable revision would rebuild ROCm from source).
  inputs.nixpkgs-rocm.url = "github:NixOS/nixpkgs/nixos-25.11";

  outputs = { self, nixpkgs, nixpkgs-rocm }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      rocmPkgs = nixpkgs-rocm.legacyPackages.${system};

      # ROCm build of PyTorch plus the project's Python dependencies, from
      # nixpkgs. Same approach as ~/rocm-flake-reference.nix: a python
      # environment with torchWithRocm instead of a uv venv (uv would install
      # the CUDA wheel from PyPI).
      gpuPython = rocmPkgs.python3.withPackages (ps: with ps; [
        torchWithRocm
        transformers
        librosa
        faiss
        pandas
        matplotlib
        tqdm
        onnxruntime
        onnx
      ]);
    in {
      devShells.${system} = {
        # Existing CPU shell for the laptop (uv-managed .venv).
        default = pkgs.mkShell {
          packages = with pkgs; [ python312 uv ffmpeg just git mpv ];

          UV_PYTHON = "${pkgs.python312}/bin/python3.12";
          UV_PYTHON_DOWNLOADS = "never";
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];

          shellHook = ''
            source .venv/bin/activate
            '';
        };

        # AMD GPU shell for the 7900 XTX desktop (ROCm, gfx1100).
        gpu = rocmPkgs.mkShell {
          packages = [ gpuPython rocmPkgs.ffmpeg rocmPkgs.just ];

          shellHook = ''
            # Device 0 is the discrete RX 7900 XTX. The integrated Radeon GPU
            # is device 1 and is not supported by ROCm, so pin to 0.
            export HIP_VISIBLE_DEVICES=0
            # RDNA3 (gfx1100) workaround: hipBLASLt can segfault in PyTorch ROCm.
            export TORCH_BLAS_PREFER_HIPBLASLT=0
            # Make src/ importable without a uv venv.
            export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
            echo "Humdex GPU shell: $(python --version 2>&1), HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"
          '';
        };
      };
    };
}
