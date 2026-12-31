"""Lectura del corpus local por lotes, en el orden de Parámetro Golfo."""

import hashlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from resources import CORPUS
from schemas.data import CorpusInput, Partition, TrainingBatch, VerifiedShard

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
BLOCK_SIZE = 1001
ROWS_PER_SHARD = 500_000
SHARD_HASHES = (
    "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
    "5245348d055dec3adbf7cadacd0bdfcdd2fb10540199445fef756f55de42087a",
    "b98679d00b9703affa381d80e31a738f94112782619ec86282370cdb29259db7",
    "05645d7d2afe9f467242ebf4f2cdf2cbb3f4788e9776c73b170ffc4c84ef1de9",
)


class TrainingCorpus:
    def __init__(self, path: Path = CORPUS) -> None:
        self.path = path

    def files(self, partition: Partition) -> tuple[Path, ...]:
        count = 1 if partition == "minigolfo" else len(SHARD_HASHES)
        return tuple(self.path / f"train-{index:05d}-of-00004.parquet" for index in range(count))

    def rows_per_epoch(self, partition: Partition) -> int:
        return sum(pq.read_metadata(path).num_rows for path in self.files(partition))

    def batches(self, inputs: CorpusInput) -> Iterator[TrainingBatch]:
        paths = self.files(inputs.partition)
        if not inputs.repeat:
            yield from self._read_pass(paths, inputs.batch_size, inputs.start_row, inputs.max_rows)
            return

        epoch_rows = self.rows_per_epoch(inputs.partition)
        if not epoch_rows:
            raise ValueError("No se puede repetir un corpus vacío")
        remaining = inputs.max_rows
        assert remaining is not None
        offset = inputs.start_row % epoch_rows
        while remaining:
            requested = min(remaining, epoch_rows - offset)
            loaded = 0
            for batch in self._read_pass(paths, inputs.batch_size, offset, requested):
                loaded += batch.input_ids.shape[0]
                yield batch
            if loaded != requested:
                raise RuntimeError(f"El corpus devolvió {loaded:,} de las {requested:,} filas previstas")
            remaining -= loaded
            offset = 0

    def _read_pass(
        self, paths: tuple[Path, ...], batch_size: int, skip: int, remaining: int | None
    ) -> Iterator[TrainingBatch]:
        for path in paths:
            with pq.ParquetFile(path) as parquet:
                if skip >= parquet.metadata.num_rows:
                    skip -= parquet.metadata.num_rows
                    continue
                for batch in parquet.iter_batches(columns=["tokens"], batch_size=batch_size):
                    if skip >= batch.num_rows:
                        skip -= batch.num_rows
                        continue
                    available = batch.num_rows - skip
                    rows = available if remaining is None else min(available, remaining)
                    column = batch.column(0).slice(skip, rows)
                    skip = 0
                    if column.null_count or not np.all(column.value_lengths().to_numpy() == BLOCK_SIZE):
                        raise ValueError(f"{path}: se esperaba un bloque válido de {BLOCK_SIZE} tokens por fila")
                    values = column.flatten()
                    if values.null_count:
                        raise ValueError(f"{path}: se encontraron tokens nulos")
                    blocks = np.array(values.to_numpy(), dtype=np.int64, copy=True).reshape(rows, BLOCK_SIZE)
                    tensor = torch.from_numpy(blocks)
                    yield TrainingBatch(input_ids=tensor[:, :-1], targets=tensor[:, 1:])
                    if remaining is not None:
                        remaining -= rows
                        if remaining == 0:
                            return

    def verify(self, partition: Partition = "golfo") -> list[VerifiedShard]:
        verified = []
        for index, path in enumerate(self.files(partition)):
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if checksum != SHARD_HASHES[index]:
                raise ValueError(f"{path}: SHA-256 distinto al de la revisión fijada")
            with pq.ParquetFile(path) as parquet:
                rows = parquet.metadata.num_rows
                if rows != ROWS_PER_SHARD or "tokens" not in parquet.schema_arrow.names:
                    raise ValueError(f"{path}: se esperaban {ROWS_PER_SHARD} filas con la columna tokens")
            verified.append(VerifiedShard(path=path, rows=rows, bytes=path.stat().st_size, sha256=checksum))
        return verified
