{
  lib,
  rustPlatform,
  pkg-config,
  openssl,
  oniguruma,
}:

rustPlatform.buildRustPackage {
  pname = "candle-semantic-router";
  version = "0.2.0";

  src = lib.cleanSourceWith {
    src = ../candle-binding;
    filter = path: type:
      !(lib.hasSuffix ".go" path)
      && !(lib.hasInfix "/target/" path)
      && !(lib.hasSuffix "go.mod" path)
      && !(lib.hasSuffix "go.sum" path);
  };

  cargoHash = "sha256-Vb3BVNEzk/2e58tEeEj6StZkFmUj/uI/oaE1ti+iCnI=";

  buildNoDefaultFeatures = true;

  nativeBuildInputs = [ pkg-config ];
  buildInputs = [
    openssl
    oniguruma
  ];

  # oniguruma for the tokenizers crate "onig" feature
  RUSTONIG_SYSTEM_LIBONIG = true;

  installPhase = ''
    runHook preInstall
    mkdir -p $out/lib
    find target -name 'libcandle_semantic_router.a' -exec cp {} $out/lib/ \;
    find target -name 'libcandle_semantic_router.so' -exec cp {} $out/lib/ \; 2>/dev/null || true
    runHook postInstall
  '';

  doCheck = false;

  meta = {
    description = "Candle BERT inference library for semantic routing (CPU)";
    license = with lib.licenses; [ mit asl20 ];
  };
}
