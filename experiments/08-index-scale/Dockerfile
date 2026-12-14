# The image of db with pgvectorscale 0.9.1, which adds the DiskANN index. PostgreSQL and
# pgvector stay those of db, and pgvectorscale loads only in a database that creates it.
ARG BASE=pgvector/pgvector:0.8.7-pg18-trixie@sha256:ab49524d18df7200b74ac9a475e1db6297fc1eb57da4c214c63d10ecc4b754fa

FROM ${BASE} AS fetch
# The release ships the package only in a zip, and the image of db has nothing to open it.
RUN apt-get update && apt-get install -y --no-install-recommends unzip
ADD --checksum=sha256:63f244a4a4ff356d972137a3c501f9359420d1bc5fdc7e0e2bafd138feaac245 \
    https://github.com/timescale/pgvectorscale/releases/download/0.9.1/pgvectorscale-0.9.1-pg18-amd64.zip \
    /tmp/pgvectorscale.zip
RUN unzip -d /tmp/pgvectorscale /tmp/pgvectorscale.zip

FROM ${BASE}
COPY --from=fetch /tmp/pgvectorscale/pgvectorscale-postgresql-18_0.9.1-Linux_amd64.deb /tmp/
RUN dpkg -i /tmp/pgvectorscale-postgresql-18_0.9.1-Linux_amd64.deb \
    && rm /tmp/pgvectorscale-postgresql-18_0.9.1-Linux_amd64.deb
