#
# training container, run in a working directory mounted under /service
#
#   docker build -t autofit2 .
#   docker run --rm -v "$PWD":/service autofit2 autofit2 demo.json
#

FROM python:3.12-slim

COPY pyproject.toml README.md LICENSE /src/
COPY src /src/src
RUN pip install --no-cache-dir "/src[dataload,onnx]" && rm -rf /src

WORKDIR /service
CMD ["/bin/bash"]
