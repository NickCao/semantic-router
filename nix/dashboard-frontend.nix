{
  lib,
  stdenvNoCC,
  nodejs,
  fetchNpmDeps,
  npmHooks,
}:

stdenvNoCC.mkDerivation {
  pname = "semantic-router-dashboard-frontend";
  version = "1.0.0";

  src = lib.cleanSourceWith {
    src = ../dashboard/frontend;
    filter = path: type:
      !(lib.hasInfix "/node_modules/" path)
      && !(lib.hasInfix "/dist/" path);
  };

  nativeBuildInputs = [
    nodejs
    npmHooks.npmConfigHook
  ];

  npmDeps = fetchNpmDeps {
    src = lib.cleanSourceWith {
      src = ../dashboard/frontend;
      filter = path: type:
        lib.hasSuffix "package.json" path
        || lib.hasSuffix "package-lock.json" path;
    };
    hash = "sha256-APxkxV+Hfd0hHslQMXmKioQmBKO6aB9ifcnvGRZ0tN0=";
  };

  buildPhase = ''
    runHook preBuild
    npm run build
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    cp -r dist $out
    runHook postInstall
  '';

  meta = {
    description = "Semantic Router dashboard frontend (React)";
    license = lib.licenses.asl20;
  };
}
