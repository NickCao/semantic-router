{
  lib,
  python3Packages,
}:

python3Packages.buildPythonApplication {
  pname = "vllm-sr";
  version = "0.3.0";
  pyproject = true;

  src = lib.cleanSourceWith {
    src = ../src/vllm-sr;
    filter = path: type:
      !(lib.hasInfix "/__pycache__/" path)
      && !(lib.hasSuffix ".pyc" path);
  };

  build-system = with python3Packages; [
    setuptools
    wheel
  ];

  dependencies = with python3Packages; [
    click
    pyyaml
    jinja2
    requests
    pydantic
    huggingface-hub
  ];

  doCheck = false;

  meta = {
    description = "CLI for vLLM Semantic Router local dev workflow";
    license = lib.licenses.asl20;
    mainProgram = "vllm-sr";
  };
}
