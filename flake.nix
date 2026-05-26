{
  description = "vLLM Semantic Router — intelligent request routing for LLM inference";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
      ];

      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;

      overlay = final: prev: {
        candle-binding-rs = final.callPackage ./nix/candle-binding.nix { };
        ml-binding-rs = final.callPackage ./nix/ml-binding.nix { };
        nlp-binding-rs = final.callPackage ./nix/nlp-binding.nix { };
        semantic-router = final.callPackage ./nix/semantic-router.nix { };
        dashboard-frontend = final.callPackage ./nix/dashboard-frontend.nix { };
        sr-dashboard = final.callPackage ./nix/dashboard.nix { };
        vllm-sr = final.callPackage ./nix/vllm-sr.nix { };
        sr-models = import ./nix/models.nix {
          inherit (final) lib fetchgit linkFarm;
        };
      };
    in
    {
      overlays.default = overlay;

      packages = forAllSystems (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ overlay ];
          };
        in
        {
          inherit (pkgs)
            candle-binding-rs
            ml-binding-rs
            nlp-binding-rs
            semantic-router
            dashboard-frontend
            sr-dashboard
            vllm-sr
            ;
          default = pkgs.semantic-router;
        }
      );

      nixosModules.default = import ./nix/module.nix;

      checks = forAllSystems (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ overlay ];
          };
        in
        {
          nixos-test = import ./nix/test.nix {
            inherit self pkgs;
            inherit (pkgs) lib;
          };
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ overlay ];
          };
        in
        {
          default = pkgs.mkShell {
            buildInputs = with pkgs; [
              go
              rustc
              cargo
              pkg-config
              openssl
              oniguruma
              python3
              nodejs
              gopls
              rust-analyzer
            ];

            RUSTONIG_SYSTEM_LIBONIG = true;
          };
        }
      );
    };
}
