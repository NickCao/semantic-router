# Model packaging for vLLM Semantic Router.
#
# Each model is fetched from HuggingFace via fetchgit with LFS.
# Pin revisions to commit SHAs for reproducibility.
# Use `nix-prefetch-git --fetch-lfs https://huggingface.co/<repo>` to get rev+hash.
{
  lib,
  fetchgit,
  linkFarm,
}:

let
  fetchHFModel =
    {
      repo,
      rev,
      hash,
    }:
    fetchgit {
      url = "https://huggingface.co/${repo}";
      inherit rev hash;
      fetchLFS = true;
    };

  # Model registry — each entry maps the router's local directory name
  # to a HuggingFace repo + pinned revision.
  #
  # To add a model:
  #   1. Run: nix-prefetch-git --fetch-lfs https://huggingface.co/<org>/<model>
  #   2. Copy the rev and hash into a new entry below.
  #   3. The key must match the router's expected models/<key> path from registry.go.
  registry = {
    mom-embedding-light = {
      repo = "sentence-transformers/all-MiniLM-L12-v2";
      rev = "a50ef00143b4d5391434df20ae11632588ac25be";
      hash = "sha256-RdwBhCelAzilDqeXm2Rv+57aZteDYRyogeibAFjMCVE=";
    };

    mmbert-embed-32k-2d-matryoshka = {
      repo = "llm-semantic-router/mmbert-embed-32k-2d-matryoshka";
      rev = "c544097d7603b10c546560e8be5d7fe0965a7909";
      hash = "sha256-rPtptd2Ah0FLDgIYjvSbFnUW1h1SD14K/OksUeYU5tY=";
    };

    mmbert32k-intent-classifier-merged = {
      repo = "llm-semantic-router/mmbert32k-intent-classifier-merged";
      rev = "379a7f9a8f8cbeb658b2ce0af9c74bec52ec60eb";
      hash = "sha256-lghOs3fx1kW18Qxmh5rhjLa3HFarBNRIVzD3xN1dzjc=";
    };

    # Add more models (run nix-prefetch-git --fetch-lfs https://huggingface.co/<repo>):
  };

  fetchModel = name: spec: fetchHFModel spec;
in
{
  inherit registry fetchModel;

  # Assemble selected models into a models/ directory tree.
  # Returns a derivation with symlinks: models/<name> -> /nix/store/...-<model>
  #
  # Usage: mkModelsDir [ "mom-embedding-light" ]
  mkModelsDir =
    selectedNames:
    let
      selected = lib.filterAttrs (name: _: lib.elem name selectedNames) registry;
      missing = lib.filter (name: !(lib.hasAttr name registry)) selectedNames;
      entries = lib.mapAttrsToList (name: spec: {
        inherit name;
        path = fetchModel name spec;
      }) selected;
    in
    assert lib.assertMsg (missing == [ ]) "Unknown models: ${lib.concatStringsSep ", " missing}. Available: ${lib.concatStringsSep ", " (lib.attrNames registry)}";
    linkFarm "semantic-router-models" entries;

  availableModels = lib.attrNames registry;
}
