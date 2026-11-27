FROM ubuntu:latest
LABEL authors="lev"

ENTRYPOINT ["top", "-b"]