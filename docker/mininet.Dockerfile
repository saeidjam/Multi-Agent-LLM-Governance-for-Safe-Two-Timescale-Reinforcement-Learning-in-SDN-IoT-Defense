FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends mininet openvswitch-switch openvswitch-common hping3 iputils-ping \
    iproute2 net-tools kmod python3 python3-numpy python3-yaml curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /repo
COPY src /repo/src
COPY sdn /repo/sdn
COPY docker/mininet-entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
