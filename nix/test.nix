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

      # The upstream envoy.yaml includes ext_authz (Authorino) which rejects
      # all requests without an auth service. Override with a minimal config
      # that only has ExtProc + dynamic cluster.
      services.semantic-router.envoy.configFile = ../deploy/local/envoy-standalone.yaml;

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
