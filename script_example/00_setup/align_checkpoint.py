import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

CHUNK = 8 << 20


def header(path):
    with path.open('rb') as source:
        length_bytes = source.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f'Truncated safetensors length: {path}')
        length = struct.unpack('<Q', length_bytes)[0]
        if length > 64 << 20:
            raise ValueError(f'Unreasonable safetensors header length: {path}')
        raw = source.read(length)
        if len(raw) != length:
            raise ValueError(f'Truncated safetensors header: {path}')
    return raw, json.loads(raw)


def padding_for(path):
    raw, metadata = header(path)
    offsets = {(8 + len(raw) + value['data_offsets'][0]) % 16
               for key, value in metadata.items() if '.experts.' in key and key.endswith('.weight')}
    if not offsets or offsets == {0}:
        return 0
    if offsets != {8}:
        raise ValueError(f'Cannot align this shard with header padding alone: {path}: {offsets}')
    return 8


def payload_hash(path, header_size):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        source.seek(8 + header_size)
        while block := source.read(CHUNK):
            digest.update(block)
        os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return digest.hexdigest()


def stat_identity(path):
    s = path.stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns)


def copy_aligned(source, destination, padding):
    raw, metadata = header(source)
    if destination.exists() or destination.is_symlink():
        new_raw, new_meta = header(destination)
        if new_meta != metadata or len(new_raw) != len(raw) + padding or padding_for(destination):
            raise ValueError(f'Existing overlay shard is incompatible: {destination}')
        source_hash = payload_hash(source, len(raw))
        if payload_hash(destination, len(new_raw)) != source_hash:
            raise ValueError(f'Existing overlay payload differs: {destination}')
        return source_hash
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix='.align-', suffix='.partial', dir=destination.parent,
                                         delete=False) as output, source.open('rb') as input_file:
            temporary = Path(output.name)
            output.write(struct.pack('<Q', len(raw) + padding))
            output.write(raw + b' ' * padding)
            input_file.seek(8 + len(raw))
            digest = hashlib.sha256()
            while block := input_file.read(CHUNK):
                digest.update(block)
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
            os.posix_fadvise(input_file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            os.posix_fadvise(output.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        source_hash = digest.hexdigest()
        if payload_hash(temporary, len(raw) + padding) != source_hash:
            raise ValueError(f'Written payload checksum mismatch: {source}')
        new_raw, new_metadata = header(temporary)
        if new_metadata != metadata or padding_for(temporary) != 0:
            raise ValueError(f'Written metadata/alignment mismatch: {source}')
        temporary.replace(destination)
        temporary = None
        return source_hash
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare(source, destination, reserve_bytes=8 << 30):
    source, destination = source.resolve(), destination.absolute()
    if destination.resolve() == source:
        raise ValueError('Destination must differ from the original checkpoint')
    shards = sorted(source.glob('*.safetensors'))
    if not shards:
        raise ValueError(f'No safetensors shards: {source}')
    pads = {p.name: padding_for(p) for p in shards}
    needed = sum(p.stat().st_size + pads[p.name] for p in shards
                 if pads[p.name] and not (destination / p.name).exists())
    destination.mkdir(parents=True, exist_ok=True)
    available = shutil.disk_usage(destination).free
    if available < needed + reserve_bytes:
        raise ValueError(f'Insufficient space: need {needed + reserve_bytes} bytes including reserve, have {available}')
    report = dict(schema=1, alignment_bytes=16, source=str(source), destination=str(destination),
                  created_at=datetime.datetime.now().astimezone().isoformat(), files={}, complete=False)
    for item in sorted(source.iterdir()):
        if not item.is_file():
            continue
        target = destination / item.name
        source_stat = stat_identity(item)
        padding = pads.get(item.name, 0)
        if padding:
            digest = copy_aligned(item, target, padding)
            entry = dict(kind='padded_copy', header_padding=padding, payload_sha256=digest)
        else:
            if target.exists() or target.is_symlink():
                if not target.is_symlink() or target.resolve() != item.resolve():
                    raise ValueError(f'Refusing to replace unrelated overlay file: {target}')
            else:
                target.symlink_to(item)
            entry = dict(kind='source_symlink', header_padding=0)
        if stat_identity(item) != source_stat:
            raise ValueError(f'Source changed during preparation: {item}')
        entry.update(source_stat=source_stat, output_stat=stat_identity(target))
        report['files'][item.name] = entry
        if item.name in pads:
            print(json.dumps(dict(file=item.name, **entry)), flush=True)
    report['complete'] = True
    pending = destination / 'alignment_manifest.json.tmp'
    pending.write_text(json.dumps(report, indent=2) + '\n')
    pending.replace(destination / 'alignment_manifest.json')
    print('ALIGNED_CHECKPOINT', destination, 'copied_shards', sum(bool(p) for p in pads.values()), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)


if __name__ == '__main__':
    main()
