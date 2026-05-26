{
  lib,
  buildGoModule,
  makeWrapper,
  candle-binding-rs,
  ml-binding-rs,
  nlp-binding-rs,
  dashboard-frontend,
}:

buildGoModule {
  pname = "semantic-router-dashboard";
  version = "1.0.0";

  # Monorepo root: go.mod chain reaches ../../candle-binding etc.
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

  sourceRoot = "source/dashboard/backend";

  vendorHash = "sha256-uxT2IdPqxPK355TwzpB1TWiz4z3qzL9BzsJSICso32I=";
  proxyVendor = true;

  # go-sqlite3 requires CGO
  env.CGO_ENABLED = "1";

  ldflags = [
    "-s"
    "-w"
  ];

  nativeBuildInputs = [ makeWrapper ];

  # The transitive Go module graph pulls in the Rust binding modules,
  # so CGO needs to find their static libraries even though the dashboard
  # binary doesn't call Rust FFI functions directly.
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
    mv $out/bin/backend $out/bin/dashboard-backend
    wrapProgram $out/bin/dashboard-backend \
      --set DASHBOARD_STATIC_DIR "${dashboard-frontend}"
  '';

  doCheck = false;

  meta = {
    description = "Semantic Router dashboard backend";
    license = lib.licenses.asl20;
    mainProgram = "dashboard-backend";
  };
}
