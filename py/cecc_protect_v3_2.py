import argparse
import os
import struct
import time
import zlib
import numpy as np

from cecc_classical_v3_2_fast import ClassicalHybridCECCFast


class CECCDataProtector:
    """
    任意のテキスト・バイナリデータを 64-bit (8-byte) 単位でチャンク分割し、
    CECC v3.2 エンジンで符号化（192-byte/block）・復号・CRC検証を行う実用ラッパー。
    """

    HEADER_FORMAT = ">QI"  # 8 bytes: 元データ長 (uint64) + 4 bytes: CRC32 (uint32)
    HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 12 bytes
    BLOCK_BYTES = 8        # 64 bits (logical_dim = 64)
    CODEWORD_BYTES = 192   # 1536 bits (ch_total = 1536)

    def __init__(self, cecc_engine: ClassicalHybridCECCFast | None = None):
        self.engine = cecc_engine if cecc_engine is not None else ClassicalHybridCECCFast(spinor_matrix_size=64)
        if self.engine.logical_dim != 64 or self.engine.ch_total != 1536:
            raise ValueError("CECCDataProtector requires standard 64-bit logical / 1536-bit physical configuration.")

    def encode_bytes(self, raw_data: bytes) -> bytes:
        """任意のバイト列をヘッダ付与・8バイト分割して CECC 符号化バイト列へ変換"""
        orig_len = len(raw_data)
        crc = zlib.crc32(raw_data) & 0xFFFFFFFF
        header = struct.pack(self.HEADER_FORMAT, orig_len, crc)
        framed_data = header + raw_data

        # 8バイト境界へゼロパディング
        rem = len(framed_data) % self.BLOCK_BYTES
        if rem != 0:
            framed_data += b"\x00" * (self.BLOCK_BYTES - rem)

        encoded_chunks = bytearray()
        for offset in range(0, len(framed_data), self.BLOCK_BYTES):
            chunk = framed_data[offset : offset + self.BLOCK_BYTES]
            logic_int = int.from_bytes(chunk, byteorder="big")
            cw_int = self.engine.encode_int(logic_int)
            encoded_chunks.extend(cw_int.to_bytes(self.CODEWORD_BYTES, byteorder="big"))

        return bytes(encoded_chunks)

    def decode_bytes(self, encoded_data: bytes) -> tuple[bytes, dict]:
        """CECC 符号化バイト列を復号し、元のバイト列と統計情報（およびCRC検証結果）を返す"""
        if len(encoded_data) % self.CODEWORD_BYTES != 0:
            raise ValueError(f"Corrupted stream length: must be a multiple of {self.CODEWORD_BYTES} bytes.")

        total_blocks = len(encoded_data) // self.CODEWORD_BYTES
        stats = {"L1_PASSIVE": 0, "L2_LOOKUP_W12": 0, "L3_OSD_W3_PLUS": 0, "total_blocks": total_blocks}
        decoded_buffer = bytearray()

        for b_idx in range(total_blocks):
            start = b_idx * self.CODEWORD_BYTES
            cw_bytes = encoded_data[start : start + self.CODEWORD_BYTES]
            noisy_int = int.from_bytes(cw_bytes, byteorder="big")

            rec_int, mode = self.engine.decode_int(noisy_int)
            stats[mode] += 1
            decoded_buffer.extend(rec_int.to_bytes(self.BLOCK_BYTES, byteorder="big"))

        if len(decoded_buffer) < self.HEADER_SIZE:
            raise ValueError("Decoded stream is shorter than header size.")

        orig_len, expected_crc = struct.unpack(self.HEADER_FORMAT, decoded_buffer[: self.HEADER_SIZE])
        payload_end = self.HEADER_SIZE + orig_len
        if payload_end > len(decoded_buffer):
            raise ValueError("Header length exceeds decoded buffer size (unrecoverable burst error).")

        recovered_data = bytes(decoded_buffer[self.HEADER_SIZE : payload_end])
        actual_crc = zlib.crc32(recovered_data) & 0xFFFFFFFF
        stats["crc_valid"] = (actual_crc == expected_crc)

        return recovered_data, stats

    def inject_channel_noise(self, encoded_data: bytes, max_flips_per_block: int = 3, seed: int = 42) -> tuple[bytes, int]:
        """高ノイズ通信路のシミュレーション：各192バイトブロックにランダムなビット反転を注入"""
        rng = np.random.default_rng(seed)
        noisy_buffer = bytearray()
        total_flips = 0

        for offset in range(0, len(encoded_data), self.CODEWORD_BYTES):
            cw_bytes = encoded_data[offset : offset + self.CODEWORD_BYTES]
            cw_int = int.from_bytes(cw_bytes, byteorder="big")
            n_flips = int(rng.integers(1, max_flips_per_block + 1))
            flip_positions = rng.choice(1536, n_flips, replace=False)

            for pos in flip_positions:
                cw_int ^= 1 << int(pos)
            total_flips += n_flips
            noisy_buffer.extend(cw_int.to_bytes(self.CODEWORD_BYTES, byteorder="big"))

        return bytes(noisy_buffer), total_flips


# ==============================================================================
# CLI エントリポイント
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="CECC v3.2 実用データ保護・ノイズ耐性伝送 CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # encode コマンド
    p_enc = subparsers.add_parser("encode", help="ファイルをCECC符号化して保護")
    p_enc.add_argument("input", help="入力ファイルパス")
    p_enc.add_argument("output", help="出力保護ファイルパス (.cecc)")

    # decode コマンド
    p_dec = subparsers.add_parser("decode", help="CECC符号化ファイルを復号して復元")
    p_dec.add_argument("input", help="入力保護ファイルパス (.cecc)")
    p_dec.add_argument("output", help="復元先ファイルパス")

    # demo コマンド（高ノイズ環境での往復検証デモ）
    p_demo = subparsers.add_parser("demo", help="テキスト/ファイルに高ノイズを注入して完全復元をテスト")
    p_demo.add_argument("--file", help="テストする任意ファイル（省略時はサンプルテキストを使用）", default=None)
    p_demo.add_argument("--max-flips", type=int, default=4, help="1ブロックあたりの最大同時ビット反転数 (1〜4)")

    args = parser.parse_args()

    t0 = time.perf_counter()
    protector = CECCDataProtector()
    print(f"[CECC Engine Ready] 初期化時間: {time.perf_counter() - t0:.2f} 秒")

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
        print(f"[Decode完了] 復元サイズ: {len(recovered):,} B | CRC一致: {stats['crc_valid']} | 所要時間: {time.perf_counter() - t_s:.4f} 秒")
        print(f"  -> 内訳: L1_PASSIVE={stats['L1_PASSIVE']}, L2_LOOKUP={stats['L2_LOOKUP_W12']}, L3_OSD={stats['L3_OSD_W3_PLUS']}")

    elif args.command == "demo":
        if args.file and os.path.exists(args.file):
            with open(args.file, "rb") as f:
                raw = f.read()
            label = f"ファイル '{args.file}'"
        else:
            raw = (
                "【CECC v3.2 通信テスト】宇宙論的ホログラフィック分配則 (1:5) と "
                "Meet-in-the-Middle 復号により、激しいビット反転ノイズ下でもデータを100%復元します。\n" * 20
            ).encode("utf-8")
            label = "サンプル日本語テキスト"

        print(f"\n--- 伝送テスト開始: {label} ({len(raw):,} bytes) ---")
        encoded = protector.encode_bytes(raw)
        noisy, total_flips = protector.inject_channel_noise(encoded, max_flips_per_block=args.max_flips)
        print(f"1. 符号化完了: {len(encoded):,} bytes ({len(encoded)//192} ブロック)")
        print(f"2. ノイズ注入: 合計 {total_flips:,} ビットの反転エラーを発生 (最大 {args.max_flips} bits/block)")

        t_dec = time.perf_counter()
        recovered, stats = protector.decode_bytes(noisy)
        dt = time.perf_counter() - t_dec

        is_identical = (raw == recovered) and stats["crc_valid"]
        print(f"3. 復号完了 ({dt:.4f} 秒):")
        print(f"   ・データ完全一致 & CRC32検証 : {'PASS (100% 完全復元)' if is_identical else 'FAIL'}")
        print(f"   ・第1層 (L1_PASSIVE 演算ゼロ) : {stats['L1_PASSIVE']} / {stats['total_blocks']} ブロック")
        print(f"   ・第2層 (L2_LOOKUP  O(1)辞書) : {stats['L2_LOOKUP_W12']} / {stats['total_blocks']} ブロック")
        print(f"   ・第3層 (L3_OSD     動的探索) : {stats['L3_OSD_W3_PLUS']} / {stats['total_blocks']} ブロック")


if __name__ == "__main__":
    main()
