{
  self,
  pkgs,
  lib,
}:

let
  mkMockResponse =
    model:
    builtins.toJSON {
      id = "chatcmpl-test";
      object = "chat.completion";
      inherit model;
      choices = [
        {
          index = 0;
          message = {
            role = "assistant";
            content = "routed to ${model}";
          };
          finish_reason = "stop";
        }
      ];
      usage = {
        prompt_tokens = 1;
        completion_tokens = 3;
        total_tokens = 4;
      };
    };
in
pkgs.testers.nixosTest {
  name = "semantic-router";

  nodes.machine =
    { pkgs, ... }:
    {
      imports = [ self.nixosModules.default ];

      nixpkgs.overlays = [ self.overlays.default ];

      virtualisation.memorySize = 4096;

      systemd.services.semantic-router.environment.LOG_LEVEL = "debug";

      # Two mock backends returning identifiable responses
      services.nginx = {
        enable = true;
        virtualHosts."small-backend" = {
          listen = [
            {
              addr = "127.0.0.1";
              port = 8000;
            }
          ];
          locations."/".return = "200 '${mkMockResponse "small-model"}'";
          locations."/".extraConfig = "default_type application/json;";
        };
        virtualHosts."large-backend" = {
          listen = [
            {
              addr = "127.0.0.1";
              port = 8001;
            }
          ];
          locations."/".return = "200 '${mkMockResponse "large-model"}'";
          locations."/".extraConfig = "default_type application/json;";
        };
      };

      services.semantic-router = {
        enable = true;
        models = [
          "mom-embedding-light"
          "mmbert-embed-32k-2d-matryoshka"
          "mmbert32k-intent-classifier-merged"
        ];
        configFile = pkgs.writeText "config.yaml" (
          builtins.toJSON {
            version = "v0.3";
            listeners = [
              {
                name = "http";
                address = "0.0.0.0";
                port = 8899;
                timeout = "30s";
              }
            ];
            providers = {
              defaults = {
                default_model = "small-model";
              };
              models = [
                {
                  name = "small-model";
                  api_format = "openai";
                  backend_refs = [
                    {
                      name = "small-backend";
                      endpoint = "127.0.0.1:8000";
                      protocol = "http";
                      weight = 100;
                      type = "chat";
                    }
                  ];
                }
                {
                  name = "large-model";
                  api_format = "openai";
                  backend_refs = [
                    {
                      name = "large-backend";
                      endpoint = "127.0.0.1:8001";
                      protocol = "http";
                      weight = 100;
                      type = "chat";
                    }
                  ];
                }
              ];
            };
            routing = {
              modelCards = [
                {
                  name = "small-model";
                  param_size = "8B";
                  context_window_size = 8192;
                  description = "Fast model for general queries.";
                }
                {
                  name = "large-model";
                  param_size = "32B";
                  context_window_size = 32768;
                  description = "Large model for technical domains.";
                }
              ];
              # Category names match category_mapping.json in the classifier model
              signals = {
                categories = [
                  { name = "computer science"; }
                  { name = "business"; }
                  { name = "economics"; }
                ];
              };
              decisions = [
                {
                  # CS queries → large model (higher priority wins ties)
                  name = "cs_route";
                  description = "Route computer science queries to the large model.";
                  priority = 200;
                  rules = {
                    operator = "AND";
                    conditions = [
                      {
                        type = "domain";
                        name = "computer science";
                      }
                    ];
                  };
                  modelRefs = [
                    { model = "large-model"; }
                  ];
                  algorithm.type = "static";
                }
                {
                  # Business/economics queries → small model
                  name = "business_route";
                  description = "Route business queries to the small model.";
                  priority = 200;
                  rules = {
                    operator = "OR";
                    conditions = [
                      {
                        type = "domain";
                        name = "business";
                      }
                      {
                        type = "domain";
                        name = "economics";
                      }
                    ];
                  };
                  modelRefs = [
                    { model = "small-model"; }
                  ];
                  algorithm.type = "static";
                }
              ];
            };
            global = {
              router = {
                config_source = "file";
                strategy = "priority";
              };
              model_catalog = {
                embeddings = {
                  semantic = {
                    bert_model_path = "models/mom-embedding-light";
                    use_cpu = true;
                  };
                };
                system = {
                  domain_classifier = "models/mmbert32k-intent-classifier-merged";
                };
                modules = {
                  classifier = {
                    domain = {
                      model_ref = "domain_classifier";
                      model_id = "models/mmbert32k-intent-classifier-merged";
                      threshold = 0.5;
                      use_cpu = true;
                      use_mmbert_32k = true;
                      category_mapping_path = "models/mmbert32k-intent-classifier-merged/category_mapping.json";
                      fallback_category = "other";
                    };
                  };
                };
              };
            };
          }
        );
        port = 50051;
        apiPort = 8080;
        metricsPort = 9190;
      };

      # Override the default envoy.yaml — the upstream one has ext_authz
      # and OpenAI/Anthropic clusters that need DNS and aren't available in the VM.
      services.semantic-router.envoy.configFile = pkgs.writeText "envoy-test.yaml" (
        builtins.toJSON {
          static_resources = {
            listeners = [
              {
                name = "listener_0";
                address.socket_address = {
                  address = "0.0.0.0";
                  port_value = 8801;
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
                              typed_config."@type" = "type.googleapis.com/envoy.extensions.filters.http.router.v3.Router";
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
                typed_extension_protocol_options."envoy.extensions.upstreams.http.v3.HttpProtocolOptions" = {
                  "@type" = "type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions";
                  explicit_http_config.http2_protocol_options = { };
                };
                load_assignment = {
                  cluster_name = "extproc_service";
                  endpoints = [
                    {
                      lb_endpoints = [
                        {
                          endpoint.address.socket_address = {
                            address = "127.0.0.1";
                            port_value = 50051;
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
                typed_extension_protocol_options."envoy.extensions.upstreams.http.v3.HttpProtocolOptions" = {
                  "@type" = "type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions";
                  explicit_http_config.http_protocol_options = { };
                };
              }
            ];
          };
          admin.address.socket_address = {
            address = "127.0.0.1";
            port_value = 19000;
          };
        }
      );

      services.semantic-router.dashboard = {
        enable = true;
        port = 3000;
      };
    };

  testScript = ''
    # Infrastructure
    machine.wait_for_unit("nginx.service")
    machine.wait_for_open_port(8000)
    machine.wait_for_open_port(8001)

    # Dashboard
    machine.wait_for_unit("semantic-router-dashboard.service")
    machine.wait_for_open_port(3000)
    machine.succeed("curl -sf http://localhost:3000/ | grep -q 'html'")

    # Models provisioned
    machine.succeed("test -f /var/lib/semantic-router/models/mmbert32k-intent-classifier-merged/model.safetensors")

    # Router fully starts
    machine.wait_for_open_port(50051, timeout=60)
    machine.wait_until_succeeds(
        "journalctl -u semantic-router -o cat | grep -q 'startup_complete'",
        timeout=60,
    )

    # Envoy proxy
    machine.wait_for_unit("semantic-router-envoy.service")
    machine.wait_for_open_port(8801, timeout=30)

    # --- Semantic routing with model="auto" ---

    # CS query should classify as "computer science" → large-model
    cs_response = machine.succeed(
        "curl -s "
        "-X POST http://localhost:8801/v1/chat/completions "
        "-H 'Content-Type: application/json' "
        "-d '{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Explain the difference between a binary search tree and a red-black tree, including their time complexity for insertion and lookup operations.\"}]}'"
    )
    assert "large-model" in cs_response, f"CS query should route to large-model, got: {cs_response}"

    # Business query should classify as "business" or "economics" → small-model
    biz_response = machine.succeed(
        "curl -s "
        "-X POST http://localhost:8801/v1/chat/completions "
        "-H 'Content-Type: application/json' "
        "-d '{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Prepare a profit and loss statement for Q3. Include operating expenses, gross margin, EBITDA, and net income.\"}]}'"
    )
    assert "small-model" in biz_response, f"Business query should route to small-model, got: {biz_response}"

    # Verify both decisions were used in the routing logs
    machine.succeed(
        "journalctl -u semantic-router -o cat | grep routing_decision | grep -q cs_route"
    )
    machine.succeed(
        "journalctl -u semantic-router -o cat | grep routing_decision | grep -q business_route"
    )
  '';
}
