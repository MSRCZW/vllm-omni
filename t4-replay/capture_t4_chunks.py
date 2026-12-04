import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
from time import perf_counter
import wave


TEXT = "This audio is being streamed from the server in real time."
RATE = 48000
SAMPLE_WIDTH = 2
CHANNELS = 1


def read_line(stream):
    line = stream.readline()
    if not line.endswith(b"\r\n"):
        raise ValueError("An HTTP chunk line ended before CRLF")
    return line


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"Expected {size} bytes, received {len(data)}")
    return data


def capture_chunks(stream, output, started):
    chunks = output / "chunks"
    chunks.mkdir()
    rows = []
    offset = 0
    with (output / "chunked-body.bin").open("wb") as wire, (output / "final.pcm").open("wb") as pcm:
        while True:
            line = read_line(stream)
            wire.write(line)
            size = int(line.split(b";", 1)[0].strip(), 16)
            if size == 0:
                while True:
                    trailer = read_line(stream)
                    wire.write(trailer)
                    if trailer == b"\r\n":
                        break
                break
            if size < 0:
                raise ValueError("A chunk size must be nonnegative")

            first = read_exact(stream, 1)
            first_s = perf_counter() - started
            data = first + read_exact(stream, size - 1)
            complete_s = perf_counter() - started
            trailer = read_exact(stream, 2)
            if trailer != b"\r\n":
                raise ValueError("The chunk payload was followed by an invalid delimiter")
            wire.write(data)
            wire.write(trailer)
            pcm.write(data)

            number = len(rows) + 1
            relative_path = f"chunks/{number:04d}.pcm"
            (output / relative_path).write_bytes(data)
            rows.append({
                "chunk": number,
                "file": relative_path,
                "pcm_offset_bytes": offset,
                "size_bytes": size,
                "first_byte_s": first_s,
                "last_byte_s": complete_s,
                "sha256": sha256(data).hexdigest(),
            })
            offset += size
    if len(rows) < 2 or offset % SAMPLE_WIDTH:
        raise ValueError("Expected multiple PCM chunks with a complete final sample")
    return rows


def verify_headers(path):
    blocks = [block for block in path.read_text().strip().split("\n\n") if block.startswith("HTTP/")]
    lines = blocks[-1].splitlines()
    if lines[0].split()[1] != "200":
        raise ValueError(lines[0])
    headers = dict((key.strip().lower(), value.strip()) for key, value in (line.split(":", 1) for line in lines[1:]))
    expected = {
        "content-type": "audio/pcm",
        "transfer-encoding": "chunked",
        "x-audio-sample-rate": str(RATE),
        "x-audio-channels": str(CHANNELS),
    }
    for name, value in expected.items():
        if headers.get(name, "").split(";", 1)[0].lower() != value:
            raise ValueError(f"{name} should be {value}")
    return headers


def summarize(output, rows, elapsed):
    pcm = (output / "final.pcm").read_bytes()
    combined = b"".join((output / row["file"]).read_bytes() for row in rows)
    if pcm != combined:
        raise ValueError("Final PCM differs from the ordered chunks")
    with wave.open(str(output / "final.wav"), "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(RATE)
        wav.writeframes(pcm)
    with (output / "chunks.csv").open("w", newline="") as trace:
        writer = csv.DictWriter(trace, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    duration = len(pcm) / (RATE * SAMPLE_WIDTH * CHANNELS)
    report = {
        "transport": "HTTP/1.1 chunked",
        "encoding": "s16le",
        "sample_rate_hz": RATE,
        "channels": CHANNELS,
        "chunk_count": len(rows),
        "bytes": len(pcm),
        "audio_duration_s": duration,
        "first_pcm_byte_s": rows[0]["first_byte_s"],
        "request_total_s": elapsed,
        "rtf": elapsed / duration,
        "timer": "Client perf_counter, relative to curl launch",
    }
    continuity_source = Path("vllm_omni/benchmarks/audio_continuity.py")
    if continuity_source.is_file():
        compute = runpy.run_path(str(continuity_source))["compute_continuity_stats"]
        stats = compute(
            [row["last_byte_s"] for row in rows],
            [row["size_bytes"] for row in rows],
            sample_rate=RATE,
            sample_width=SAMPLE_WIDTH,
            channels=CHANNELS,
        )
        report["continuity"] = asdict(stats)
        report["continuity_threshold_s"] = 0.1
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Capture the raw HTTP chunks of the VoxCPM2 T4 request")
    parser.add_argument("--api-base", required=True, help="For example, http://127.0.0.1:18000")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="voxcpm2")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True)
    payload = {
        "model": args.model,
        "input": TEXT,
        "voice": "default",
        "stream": True,
        "stream_format": "audio",
        "response_format": "pcm",
    }
    request_path = output / "request.json"
    request_path.write_text(json.dumps(payload, indent=2) + "\n")
    header_path = output / "headers.txt"
    command = [
        "curl", "--fail-with-body", "--silent", "--show-error", "--max-time", "300",
        "--http1.1", "--no-buffer", "--raw", "--dump-header", str(header_path),
        "--header", "Content-Type: application/json", "--data-binary", f"@{request_path}",
        f"{args.api_base.rstrip('/')}/v1/audio/speech",
    ]
    with (output / "curl.log").open("wb") as log:
        started = perf_counter()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as request:
            try:
                rows = capture_chunks(request.stdout, output, started)
            except Exception:
                if request.poll() is None:
                    request.terminate()
                raise
            status = request.wait()
        elapsed = perf_counter() - started
    if status != 0:
        raise RuntimeError(f"curl exited {status}. See {output / 'curl.log'}")
    verify_headers(header_path)
    print(json.dumps(summarize(output, rows, elapsed), indent=2))


if __name__ == "__main__":
    main()
