{
  lib,
  rustPlatform,
}:

rustPlatform.buildRustPackage {
  pname = "ml-semantic-router";
  version = "0.1.0";

  src = lib.cleanSourceWith {
    src = ../ml-binding;
    filter = path: type:
      !(lib.hasSuffix ".go" path)
      && !(lib.hasInfix "/target/" path)
      && !(lib.hasSuffix "go.mod" path)
      && !(lib.hasSuffix "go.sum" path);
  };

  cargoHash = "sha256-llNQAN32kqc/BUFHde3lPsIR9QcRFjaLayifJTx4qIg=";

  installPhase = ''
    runHook preInstall
    mkdir -p $out/lib
    find target -name 'libml_semantic_router.a' -exec cp {} $out/lib/ \;
    find target -name 'libml_semantic_router.so' -exec cp {} $out/lib/ \; 2>/dev/null || true
    runHook postInstall
  '';

  doCheck = false;

  meta = {
    description = "Linfa-based ML algorithms binding for semantic routing";
    license = lib.licenses.asl20;
  };
}
