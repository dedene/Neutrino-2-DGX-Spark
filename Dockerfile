# syntax=docker/dockerfile:1
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d AS base
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && apt-get clean

FROM base AS build
RUN apt-get install -y --no-install-recommends build-essential git python3
ARG N2_COMMIT=9b2de976480a5f4feae3499ff2af390f2bf6d5c9
RUN git init -q /src && git -C /src fetch -q --depth=1 https://github.com/jan-bures/neutrino2-pascal.git "${N2_COMMIT}" \
    && git -C /src checkout -q --detach FETCH_HEAD && test "$(git -C /src rev-parse HEAD)" = "${N2_COMMIT}"
WORKDIR /recipe
COPY tools/build.sh tools/
COPY patches/ patches/
COPY kernels/ kernels/
COPY engine/batch.h engine/packed_draft.h engine/thinking_guard.h engine/prefix_plan.h engine/
RUN bash tools/build.sh /src /out

FROM base
COPY --from=build /out/neutrino2 /usr/local/bin/neutrino2
COPY --from=build /out/test_parity /usr/local/bin/test_parity
COPY --from=build /out/LICENSE /out/MODEL_LICENSE.md /out/NOTICE /usr/share/doc/neutrino2/
COPY LICENSE /usr/share/doc/neutrino2/RECIPE_LICENSE
ENTRYPOINT ["/usr/local/bin/neutrino2"]
CMD ["--version"]
