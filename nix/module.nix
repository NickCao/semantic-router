{
  config,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.services.semantic-router;
  modelsLib = import ./models.nix {
    inherit lib;
    inherit (pkgs) fetchgit linkFarm;
  };

  defaultEnvoyConfig = ../deploy/local/envoy-standalone.yaml;
in
{
  options.services.semantic-router = {
    enable = lib.mkEnableOption "vLLM Semantic Router";

    package = lib.mkPackageOption pkgs "semantic-router" { };

    configFile = lib.mkOption {
      type = lib.types.path;
      description = "Path to the router YAML configuration file.";
    };

    models = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      example = [ "mom-embedding-light" "mmbert32k-intent-classifier-merged" ];
      description = ''
        List of model names to provision from the Nix store.
        Available models: ${lib.concatStringsSep ", " modelsLib.availableModels}.
        Models are symlinked into the router's working directory at startup.
        Models not listed here will be downloaded at runtime via huggingface-cli.
      '';
    };

    port = lib.mkOption {
      type = lib.types.port;
      default = 50051;
      description = "gRPC ExtProc listen port.";
    };

    apiPort = lib.mkOption {
      type = lib.types.port;
      default = 8080;
      description = "Router API server listen port.";
    };

    metricsPort = lib.mkOption {
      type = lib.types.port;
      default = 9190;
      description = "Prometheus metrics listen port.";
    };

    enableAPI = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Enable the router API server.";
    };

    extraFlags = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Extra command-line flags passed to the router binary.";
    };

    envoy = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = cfg.enable;
        defaultText = lib.literalExpression "config.services.semantic-router.enable";
        description = "Deploy Envoy as the front proxy with ExtProc filter.";
      };

      package = lib.mkPackageOption pkgs "envoy-bin" { };

      configFile = lib.mkOption {
        type = lib.types.path;
        default = defaultEnvoyConfig;
        defaultText = lib.literalExpression "deploy/local/envoy.yaml";
        description = "Envoy configuration file. Defaults to the upstream deploy/local/envoy.yaml.";
      };
    };

    dashboard = {
      enable = lib.mkEnableOption "Semantic Router dashboard";

      package = lib.mkPackageOption pkgs "sr-dashboard" { };

      port = lib.mkOption {
        type = lib.types.port;
        default = 3000;
        description = "Dashboard HTTP listen port.";
      };

      extraFlags = lib.mkOption {
        type = lib.types.listOf lib.types.str;
        default = [ ];
        description = "Extra command-line flags passed to the dashboard binary.";
      };
    };
  };

  config = lib.mkMerge [
    (lib.mkIf cfg.enable {
      systemd.services.semantic-router = {
        description = "vLLM Semantic Router";
        after = [ "network-online.target" ];
        wants = [ "network-online.target" ];
        wantedBy = [ "multi-user.target" ];

        path = [
          (pkgs.python3.withPackages (ps: [ ps.huggingface-hub ]))
        ];

        preStart =
          let
            modelsDir = modelsLib.mkModelsDir cfg.models;
          in
          lib.optionalString (cfg.models != [ ]) ''
            mkdir -p /var/lib/semantic-router/models
            for model in ${modelsDir}/*; do
              name=$(basename "$model")
              ln -sfn "$model" "/var/lib/semantic-router/models/$name"
            done
          '';

        serviceConfig = {
          ExecStart = lib.concatStringsSep " " ([
            (lib.getExe cfg.package)
            "-config"
            (toString cfg.configFile)
            "-port"
            (toString cfg.port)
            "-api-port"
            (toString cfg.apiPort)
            "-metrics-port"
            (toString cfg.metricsPort)
            "-enable-api=${lib.boolToString cfg.enableAPI}"
          ] ++ cfg.extraFlags);

          DynamicUser = true;
          StateDirectory = "semantic-router";
          WorkingDirectory = "/var/lib/semantic-router";
          Restart = "on-failure";
          RestartSec = 5;

          ProtectSystem = "strict";
          ProtectHome = true;
          PrivateTmp = true;
          NoNewPrivileges = true;
          ReadWritePaths = [ "/var/lib/semantic-router" ];
        };
      };
    })

    (lib.mkIf cfg.envoy.enable {
      systemd.services.semantic-router-envoy = {
        description = "Envoy proxy for Semantic Router";
        after = [
          "network-online.target"
          "semantic-router.service"
        ];
        wants = [ "network-online.target" ];
        requires = [ "semantic-router.service" ];
        wantedBy = [ "multi-user.target" ];

        serviceConfig = {
          ExecStart = "${lib.getExe cfg.envoy.package} -c ${cfg.envoy.configFile}";
          DynamicUser = true;
          Restart = "on-failure";
          RestartSec = 5;

          ProtectSystem = "strict";
          ProtectHome = true;
          PrivateTmp = true;
          NoNewPrivileges = true;
        };
      };
    })

    (lib.mkIf cfg.dashboard.enable {
      systemd.services.semantic-router-dashboard = {
        description = "vLLM Semantic Router Dashboard";
        after = [ "network-online.target" ];
        wants = [ "network-online.target" ];
        wantedBy = [ "multi-user.target" ];

        serviceConfig = {
          ExecStart = lib.concatStringsSep " " ([
            (lib.getExe cfg.dashboard.package)
            "-port"
            (toString cfg.dashboard.port)
          ] ++ cfg.dashboard.extraFlags);

          DynamicUser = true;
          StateDirectory = "semantic-router-dashboard";
          WorkingDirectory = "/var/lib/semantic-router-dashboard";
          Restart = "on-failure";
          RestartSec = 5;

          ProtectSystem = "strict";
          ProtectHome = true;
          PrivateTmp = true;
          NoNewPrivileges = true;
          ReadWritePaths = [ "/var/lib/semantic-router-dashboard" ];
        };
      };
    })
  ];
}
