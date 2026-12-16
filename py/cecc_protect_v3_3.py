import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import pickle
import struct
import time
import zlib
import numpy as np

from cecc_classical_v3_3_fast import ClassicalHybridCECCv33

# マルチプロセスワーカー用のグローバルエンジン保持変数
_WORKER_ENGINE: ClassicalHybridCECCv33 | None = None

def _init_worker(cache_path: str):
    """各ワーカープロセス起動時にキャッシュからエンジンを高速ロード"""
    global _WORKER_ENGINE
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            _WORKER_ENGINE = pickle.load(f)
    else:
        _WORKER_ENGINE = ClassicalHybridCECCv33(spinor_matrix_size=64, max_lookup_weight=2)

def _encode_chunk_worker(chunk_bytes: bytes) -> bytes:
    """ワーカープロセスで複数ブロックを一括エンコード"""
    assert _WORKER_ENGINE is not None
    out = bytearray()
    for offset in range(0, len(chunk_bytes), 8):
        logic_int = int.from_bytes(chunk_bytes[offset : offset + 8], byteorder="big")
        cw_int = _WORKER_ENGINE.encode_int(logic_int)
        out.extend(cw_int.to_bytes(192, byteorder="big"))
    return bytes(out)

def _decode_chunk_worker(encoded_chunk: bytes) -> tuple[bytes, dict]:
    """ワーカープロセスで複数ブロックを一括デコード"""
    assert _WORKER_ENGINE is not None
    stats = {"L1_PASSIVE": 0, "L2_LOOKUP_W12": 0, "L3_OSD_W3_PLUS": 0}
    out = bytearray()
    for offset in range(0, len(encoded_chunk), 192):
        noisy_int = int.from_bytes(encoded_chunk[offset : offset + 192], byteorder="big")
        rec_int, mode = _WORKER_ENGINE.decode_int(noisy_int)
        stats[mode] += 1
        out.extend(rec_int.to_bytes(8, byteorder="big"))
    return bytes(out), stats

class CECCDataProtectorV33:
    """
    【CECC v3.3 実用ファイル保護・並列ストリーミングエンジン】
    - 辞書・行列キャッシュによる即時起動（< 0.05秒）
    - マルチプロセス並列化による高速エンコード／デコード
    - 見逃しエラーゼロ監査済みエンジンによる完全保護 + CRC32検証
    """

    HEADER_FORMAT = ">QI"  # 8 bytes: 元データ長 + 4 bytes: CRC32
    HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 12 bytes
    BLOCK_BYTES = 8        # 64 bits
    CODEWORD_BYTES = 192   # 1536 bits

    def __init__(self, cache_path: str = ".cecc_v33_n64.cache", workers: int | None = None):
        self.cache_path = os.path.abspath(cache_path)
        self.workers = workers if workers is not None else max(1, os.cpu_count() or 1)
        self.engine = self._load_or_build_engine()

    def _load_or_build_engine(self) -> ClassicalHybridCECCv33:
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as f:
                return pickle.load(f)

        engine = ClassicalHybridCECCv33(spinor_matrix_size=64, max_lookup_weight=2)
        with open(self.cache_path, "wb") as f:
            pickle.dump(engine, f, protocol=pickle.HIGHEST_PROTOCOL)
        return engine

    def encode_bytes(self, raw_data: bytes, parallel: bool = True) -> bytes:
        orig_len = len(raw_data)
        crc = zlib.crc32(raw_data) & 0xFFFFFFFF
        framed_data = struct.pack(self.HEADER_FORMAT, orig_len, crc) + raw_data

        rem = len(framed_data) % self.BLOCK_BYTES
        if rem != 0:
            framed_data += b"\x00" * (self.BLOCK_BYTES - rem)

        total_blocks = len(framed_data) // self.BLOCK_BYTES
        # ブロック数が少ない場合はオーバーヘッドを避けてシングルスレッド実行
        if not parallel or self.workers <= 1 or total_blocks < 256:
            out = bytearray()
            for offset in range(0, len(framed_data), self.BLOCK_BYTES):
                logic_int = int.from_bytes(framed_data[offset : offset + self.BLOCK_BYTES], byteorder="big")
                cw_int = self.engine.encode_int(logic_int)
                out.extend(cw_int.to_bytes(self.CODEWORD_BYTES, byteorder="big"))
            return bytes(out)

        # ワーカー数に応じてチャンク分割
        blocks_per_worker = max(64, (total_blocks + self.workers - 1) // self.workers)
        chunk_byte_size = blocks_per_worker * self.BLOCK_BYTES
        chunks = [framed_data[i : i + chunk_byte_size] for i in range(0, len(framed_data), chunk_byte_size)]

        with ProcessPoolExecutor(
            max_workers=self.workers, initializer=_init_worker, initargs=(self.cache_path,)
        ) as executor:
            results = list(executor.map(_encode_chunk_worker, chunks))

        return b"".join(results)

    def decode_bytes(self, encoded_data: bytes, parallel: bool = True) -> tuple[bytes, dict]:
        if len(encoded_data) % self.CODEWORD_BYTES != 0:
            raise ValueError(f"Corrupted stream length: must be a multiple of {self.CODEWORD_BYTES} bytes.")

        total_blocks = len(encoded_data) // self.CODEWORD_BYTES
        total_stats = {"L1_PASSIVE": 0, "L2_LOOKUP_W12": 0, "L3_OSD_W3_PLUS": 0, "total_blocks": total_blocks}

        if not parallel or self.workers <= 1 or total_blocks < 128:
            decoded_buffer = bytearray()
            for offset in range(0, len(encoded_data), self.CODEWORD_BYTES):
                noisy_int = int.from_bytes(encoded_data[offset : offset + self.CODEWORD_BYTES], byteorder="big")
                rec_int, mode = self.engine.decode_int(noisy_int)
                total_stats[mode] += 1
                decoded_buffer.extend(rec_int.to_bytes(self.BLOCK_BYTES, byteorder="big"))
        else:
            blocks_per_worker = max(32, (total_blocks + self.workers - 1) // self.workers)
            chunk_byte_size = blocks_per_worker * self.CODEWORD_BYTES
            chunks = [encoded_data[i : i + chunk_byte_size] for i in range(0, len(encoded_data), chunk_byte_size)]

            with ProcessPoolExecutor(
                max_workers=self.workers, initializer=_init_worker, initargs=(self.cache_path,)
            ) as executor:
                results = list(executor.map(_decode_chunk_worker, chunks))

            decoded_buffer = bytearray()
            for dec_chunk, st in results:
                decoded_buffer.extend(dec_chunk)
                total_stats["L1_PASSIVE"] += st["L1_PASSIVE"]
                total_stats["L2_LOOKUP_W12"] += st["L2_LOOKUP_W12"]
                total_stats["L3_OSD_W3_PLUS"] += st["L3_OSD_W3_PLUS"]

        if len(decoded_buffer) < self.HEADER_SIZE:
            raise ValueError("Decoded stream is shorter than header size.")

        orig_len, expected_crc = struct.unpack(self.HEADER_FORMAT, decoded_buffer[: self.HEADER_SIZE])
        payload_end = self.HEADER_SIZE + orig_len
        if payload_end > len(decoded_buffer):
            raise ValueError("Header length exceeds decoded buffer size.")

        recovered_data = bytes(decoded_buffer[self.HEADER_SIZE : payload_end])
        actual_crc = zlib.crc32(recovered_data) & 0xFFFFFFFF
        total_stats["crc_valid"] = (actual_crc == expected_crc)

        return recovered_data, total_stats

    def inject_channel_noise(self, encoded_data: bytes, max_flips_per_block: int = 4, seed: int = 42) -> tuple[bytes, int]:
        rng = np.random.default_rng(seed)
        noisy_buffer = bytearray()
        total_flips = 0
        for offset in range(0, len(encoded_data), self.CODEWORD_BYTES):
            cw_int = int.from_bytes(encoded_data[offset : offset + self.CODEWORD_BYTES], byteorder="big")
            n_flips = int(rng.integers(1, max_flips_per_block + 1))
            for pos in rng.choice(1536, n_flips, replace=False):
                cw_int ^= 1 << int(pos)
            total_flips += n_flips
            noisy_buffer.extend(cw_int.to_bytes(self.CODEWORD_BYTES, byteorder="big"))
        return bytes(noisy_buffer), total_flips

# ==============================================================================
# CLI エントリポイント
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="CECC v3.3 並列データ保護・高速復元 CLI")
    parser.add_argument("--workers", type=int, default=None, help="並列ワーカー数（省略時は全CPUコアを使用）")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_enc = subparsers.add_parser("encode", help="ファイルをCECC符号化して保護")
    p_enc.add_argument("input", help="入力ファイルパス")
    p_enc.add_argument("output", help="出力保護ファイルパス (.cecc)")

    p_dec = subparsers.add_parser("decode", help="CECC符号化ファイルを並列復号して復元")
    p_dec.add_argument("input", help="入力保護ファイルパス (.cecc)")
    p_dec.add_argument("output", help="復元先ファイルパス")

    p_demo = subparsers.add_parser("demo", help="高ノイズを注入して並列完全復元をテスト")
    p_demo.add_argument("--file", help="テストする任意ファイル", default=None)
    p_demo.add_argument("--max-flips", type=int, default=4, help="1ブロックあたりの最大同時ビット反転数")

    args = parser.parse_args()

    t0 = time.perf_counter()
    protector = CECCDataProtectorV33(workers=args.workers)
    t_init = time.perf_counter() - t0
    print(
        f"[CECC v3.3 Ready] 起動時間: {t_init:.4f} 秒 | 並列コア数: {protector.workers} | "
        f"監査状態: {protector.engine.audit_report}"
    )

    if args.command == "encode":
        with open(args.input, "rb") as f:
            raw = f.read()
        t_s = time.perf_counter()
        encoded = protector.encode_bytes(raw)
        with open(args.output, "wb") as f:
            f.write(encoded)
        print(f"[Encode完了] {len(raw):,} B -> {len(encoded):,} B ({time.perf_counter() - t_s:.4f} 秒)")

    elif args.command == "decode":
        with open(args.input, "rb") as f:
            encoded = f.read()
        t_s = time.perf_counter()
        recovered, stats = protector.decode_bytes(encoded)
        with open(args.output, "wb") as f:
            f.write(recovered)
        print(f"[Decode完了] 復元サイズ: {len(recovered):,} B | CRC一致: {stats['crc_valid']} | 時間: {time.perf_counter() - t_s:.4f} 秒")
        print(f"  -> 内訳: L1_PASSIVE={stats['L1_PASSIVE']}, L2_LOOKUP={stats['L2_LOOKUP_W12']}, L3_OSD={stats['L3_OSD_W3_PLUS']}")

    elif args.command == "demo":
        if args.file and os.path.exists(args.file):
            with open(args.file, "rb") as f:
                raw = f.read()
            label = f"ファイル '{args.file}'"
        else:
            raw = ("【CECC v3.3 並列通信テスト】高ノイズ下でも100%復元します。\n" * 50).encode("utf-8")
            label = "サンプル日本語テキスト"

        print(f"\n--- 並列伝送テスト開始: {label} ({len(raw):,} bytes) ---")
        encoded = protector.encode_bytes(raw)
        noisy, total_flips = protector.inject_channel_noise(encoded, max_flips_per_block=args.max_flips)
        print(f"1. 符号化完了: {len(encoded):,} bytes ({len(encoded)//192} ブロック)")
        print(f"2. ノイズ注入: 合計 {total_flips:,} ビットの反転エラーを発生 (最大 {args.max_flips} bits/block)")

        t_dec = time.perf_counter()
        recovered, stats = protector.decode_bytes(noisy)
        dt = time.perf_counter() - t_dec

        is_identical = (raw == recovered) and stats["crc_valid"]
        print(f"3. 並列復号完了 ({dt:.4f} 秒):")
        print(f"   ・データ完全一致 & CRC32検証 : {'PASS (100% 完全復元)' if is_identical else 'FAIL'}")
        print(f"   ・第1層 (L1_PASSIVE 演算ゼロ) : {stats['L1_PASSIVE']} / {stats['total_blocks']} ブロック")
        print(f"   ・第2層 (L2_LOOKUP  O(1)辞書) : {stats['L2_LOOKUP_W12']} / {stats['total_blocks']} ブロック")
        print(f"   ・第3層 (L3_OSD     動的探索) : {stats['L3_OSD_W3_PLUS']} / {stats['total_blocks']} ブロック")


if __name__ == "__main__":
    main()
