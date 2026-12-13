FROM python:3.12-slim
WORKDIR /repo
COPY pyproject.toml README.md /repo/
COPY src /repo/src
COPY configs /repo/configs
COPY tests /repo/tests
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"
ENTRYPOINT ["ttgov"]
CMD ["--help"]
