FROM python:3.9-slim
RUN pip install --no-cache-dir "setuptools<58" wheel "pbr<6" \
 && PBR_VERSION=4.34 pip install --no-cache-dir --no-build-isolation "ryu==4.34" "eventlet==0.30.2" "dnspython<2.3"
WORKDIR /app
COPY sdn/ryu_ttgov.py /app/ryu_ttgov.py
EXPOSE 6653 8080
HEALTHCHECK --interval=3s --timeout=2s --retries=40 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ttgov/telemetry', timeout=2)"
CMD ["ryu-manager", "--ofp-tcp-listen-port", "6653", "--wsapi-host", "0.0.0.0", "--wsapi-port", "8080", "/app/ryu_ttgov.py"]
