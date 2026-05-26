{
  lib,
  rustPlatform,
}:

rustPlatform.buildRustPackage {
  pname = "nlp-binding";
  version = "0.1.0";

  src = lib.cleanSourceWith {
    src = ../nlp-binding;
    filter = path: type:
      !(lib.hasSuffix ".go" path)
      && !(lib.hasInfix "/target/" path)
      && !(lib.hasSuffix "go.mod" path)
      && !(lib.hasSuffix "go.sum" path);
  };

  cargoHash = "sha256-xpND7/mdICR4M8JDb5lXpm+SRePoXIBCeFhvLA0963c=";

  installPhase = ''
    runHook preInstall
    mkdir -p $out/lib
    find target -name 'libnlp_binding.a' -exec cp {} $out/lib/ \;
    find target -name 'libnlp_binding.so' -exec cp {} $out/lib/ \; 2>/dev/null || true
    runHook postInstall
  '';

  doCheck = false;

  meta = {
    description = "BM25 and N-gram keyword classification binding for semantic routing";
    license = with lib.licenses; [ mit asl20 ];
  };
}
