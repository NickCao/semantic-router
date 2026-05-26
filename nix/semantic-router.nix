{
  lib,
  buildGoModule,
  candle-binding-rs,
  ml-binding-rs,
  nlp-binding-rs,
}:

buildGoModule {
  pname = "semantic-router";
  version = "0.1.0";

  # Monorepo root: go.mod has replace directives to ../../candle-binding etc.
  # Filter out non-Go dirs so nix/test edits don't trigger Go rebuilds.
  src = lib.cleanSourceWith {
    src = ./..;
    filter = path: type:
      let
        root = toString ./..;
        relPath = lib.removePrefix root path;
      in
      !(lib.hasPrefix "/nix" relPath)
      && !(lib.hasInfix "/node_modules/" path)
      && !(lib.hasInfix "/target/" path)
      && !(lib.hasPrefix "/website" relPath)
      && !(lib.hasPrefix "/bench" relPath)
      && !(lib.hasSuffix "flake.nix" path)
      && !(lib.hasSuffix "flake.lock" path);
  };

  sourceRoot = "source/src/semantic-router";

  vendorHash = "sha256-Rx7fWk+IFY0cKRKM7rKCShPVDQt72x0HZyM9zMBfBnY=";
  proxyVendor = true;

  env.CGO_ENABLED = "1";

  tags = [ "milvus" ];
  subPackages = [ "cmd" ];
  ldflags = [
    "-s"
    "-w"
  ];

  # Rewrite CGO LDFLAGS from ${SRCDIR}/target/release to Nix store paths
  preBuild = ''
    substituteInPlace ../../candle-binding/semantic-router.go \
      --replace-fail '-L''${SRCDIR}/target/release' \
                     '-L${candle-binding-rs}/lib'
    substituteInPlace ../../ml-binding/ml_binding.go \
      --replace-fail '-L''${SRCDIR}/target/release' \
                     '-L${ml-binding-rs}/lib'
    substituteInPlace ../../nlp-binding/nlp_binding.go \
      --replace-fail '-L''${SRCDIR}/target/release' \
                     '-L${nlp-binding-rs}/lib'
  '';

  postInstall = ''
    mv $out/bin/cmd $out/bin/router
  '';

  doCheck = false;

  meta = {
    description = "Envoy ExtProc semantic router for LLM inference";
    license = lib.licenses.asl20;
    mainProgram = "router";
  };
}
