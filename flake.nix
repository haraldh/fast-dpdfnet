{
  description = "fast-dpdfnet development shell (Python exporter/runtime + Rust runtime)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs { inherit system; };

        python = pkgs.python3.withPackages (
          ps: with ps; [
            # runtime
            numpy
            onnxruntime
            # convert / export
            onnx
            onnxscript
            torch
            # audio + dev
            scipy
            pytest
          ]
        );
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [
            python

            # Rust runtime (rust/)
            pkgs.cargo
            pkgs.rustc
            pkgs.clippy
            pkgs.rustfmt
            pkgs.rust-analyzer
          ];

          # Lets rust-analyzer resolve `std`/`core`
          RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";

          # Keep broken/incompatible ~/.local site-packages out of the nix Python
          PYTHONNOUSERSITE = "1";

          shellHook = ''
            export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
          '';
        };
      }
    );
}
