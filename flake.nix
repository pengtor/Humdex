{
  description = "music-search-engine dev shell";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.nixpkgs-rocm.url = "github:NixOS/nixpkgs/nixos-25.11";

  outputs = { self, nixpkgs, nixpkgs-rocm }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      rocmPkgs = nixpkgs-rocm.legacyPackages.${system};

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
        default = pkgs.mkShell {
          packages = with pkgs; [ python312 uv ffmpeg just git mpv ];

          UV_PYTHON = "${pkgs.python312}/bin/python3.12";
          UV_PYTHON_DOWNLOADS = "never";
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];

          shellHook = ''
            source .venv/bin/activate
            '';
        };

        gpu = rocmPkgs.mkShell {
          packages = [ gpuPython rocmPkgs.ffmpeg rocmPkgs.just ];

          shellHook = ''
            export HIP_VISIBLE_DEVICES=0
            export TORCH_BLAS_PREFER_HIPBLASLT=0
            export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
            echo "Humdex GPU shell: $(python --version 2>&1), HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"
          '';
        };
      };
    };
}
