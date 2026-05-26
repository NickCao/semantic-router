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

  envoyConfig = pkgs.writeText "envoy.yaml" (
    builtins.toJSON {
      static_resources = {
        listeners = [
          {
            name = "listener_0";
            address = {
              socket_address = {
                address = "0.0.0.0";
                port_value = cfg.envoy.listenPort;
              };
            };
            filter_chains = [
              {
                filters = [
                  {
                    name = "envoy.filters.network.http_connection_manager";
                    typed_config = {
                      "@type" = "type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager";
                      stat_prefix = "ingress_http";
                      route_config = {
                        name = "local_route";
                        virtual_hosts = [
                          {
                            name = "local_service";
                            domains = [ "*" ];
                            request_headers_to_remove = [
                              "x-vsr-looper-request"
                              "x-vsr-looper-secret"
                              "x-vsr-looper-decision"
                              "x-vsr-looper-iteration"
                              "x-authz-user-id"
                              "x-authz-user-groups"
                            ];
                            routes = [
                              {
                                match.prefix = "/";
                                route = {
                                  cluster = "vllm_dynamic_cluster";
                                  timeout = "300s";
                                };
                              }
                            ];
                          }
                        ];
                      };
                      http_filters = [
                        {
                          name = "envoy.filters.http.ext_proc";
                          typed_config = {
                            "@type" = "type.googleapis.com/envoy.extensions.filters.http.ext_proc.v3.ExternalProcessor";
                            grpc_service.envoy_grpc.cluster_name = "extproc_service";
                            allow_mode_override = true;
                            processing_mode = {
                              request_header_mode = "SEND";
                              response_header_mode = "SEND";
                              request_body_mode = "BUFFERED";
                              response_body_mode = "BUFFERED";
                              request_trailer_mode = "SKIP";
                              response_trailer_mode = "SKIP";
                            };
                            failure_mode_allow = true;
                            message_timeout = "300s";
                          };
                        }
                        {
                          name = "envoy.filters.http.router";
                          typed_config = {
                            "@type" = "type.googleapis.com/envoy.extensions.filters.http.router.v3.Router";
                            suppress_envoy_headers = true;
                          };
                        }
                      ];
                      stream_idle_timeout = "300s";
                      request_timeout = "300s";
                    };
                  }
                ];
              }
            ];
          }
        ];

        clusters = [
          {
            name = "extproc_service";
            connect_timeout = "5s";
            type = "STATIC";
            lb_policy = "ROUND_ROBIN";
            typed_extension_protocol_options = {
              "envoy.extensions.upstreams.http.v3.HttpProtocolOptions" = {
                "@type" = "type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions";
                explicit_http_config.http2_protocol_options = { };
              };
            };
            load_assignment = {
              cluster_name = "extproc_service";
              endpoints = [
                {
                  lb_endpoints = [
                    {
                      endpoint.address.socket_address = {
                        address = "127.0.0.1";
                        port_value = cfg.port;
                      };
                    }
                  ];
                }
              ];
            };
          }
          {
            name = "vllm_dynamic_cluster";
            connect_timeout = "300s";
            per_connection_buffer_limit_bytes = 52428800;
            type = "ORIGINAL_DST";
            lb_policy = "CLUSTER_PROVIDED";
            original_dst_lb_config = {
              use_http_header = true;
              http_header_name = "x-vsr-destination-endpoint";
            };
            typed_extension_protocol_options = {
              "envoy.extensions.upstreams.http.v3.HttpProtocolOptions" = {
                "@type" = "type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions";
                explicit_http_config.http_protocol_options = { };
              };
            };
          }
        ];
      };

      admin = {
        address.socket_address = {
          address = "127.0.0.1";
          port_value = cfg.envoy.adminPort;
        };
      };
    }
  );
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

      listenPort = lib.mkOption {
        type = lib.types.port;
        default = 8801;
        description = "Envoy HTTP listener port (the public-facing port for chat completions).";
      };

      adminPort = lib.mkOption {
        type = lib.types.port;
        default = 19000;
        description = "Envoy admin interface port.";
      };

      configFile = lib.mkOption {
        type = lib.types.path;
        default = envoyConfig;
        defaultText = lib.literalExpression "auto-generated ExtProc config";
        description = "Envoy configuration file. Defaults to an auto-generated config wiring ExtProc to the router.";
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
