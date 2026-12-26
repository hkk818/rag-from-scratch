import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import rag


METHODS = ("tfidf", "bm25")


class TextTests(unittest.TestCase):
    def test_window_size_and_overlap(self):
        for size, overlap, expected in [
            (4, 0, ["abcd", "efgh", "i"]),
            (5, 2, ["abcde", "defgh", "ghi"]),
            (4, 3, ["abcd", "bcde", "cdef", "defg", "efgh", "fghi"]),
        ]:
            with self.subTest(size=size, overlap=overlap):
                self.assertEqual(list(rag.split_text("abcdefghi", size, overlap)), expected)

    def test_paragraph_boundary_keeps_overlap(self):
        chunks = list(rag.split_text("甲乙丙丁\n\n戊己庚", 6, 1))
        self.assertEqual(chunks, ["甲乙丙丁", "丁\n\n戊己庚"])

    def test_short_and_exact_size_documents_have_no_extra_tail(self):
        for text in ("云", "云港星图"):
            self.assertEqual(list(rag.split_text(text, 4, 2)), [text])

    def test_empty_document(self):
        for text in ("", " \n\t "):
            self.assertEqual(list(rag.split_text(text, 3, 1)), [])

    def test_invalid_window(self):
        for size, overlap in [(0, 0), (3, -1), (3, 3), (3, 4)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                list(rag.split_text("星图", size, overlap))

    def test_ngrams_respect_boundaries_and_repeated_characters(self):
        self.assertCountEqual(
            rag.tokenize("月光灯，云 Q7 星星"),
            ["月", "光", "灯", "月光", "光灯", "云", "q7", "星", "星", "星星"],
        )


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.snapshot = self.root / "index.json"

    def write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def build(self):
        index = rag.TfidfIndex(chunk_size=48, overlap=8)
        index.add_documents(rag.document_paths(self.root))
        return index

    def travel_index(self):
        self.write("night.md", "星桥列车夜间巡航。")
        self.write("tickets.txt", "星桥列车换票窗口在蓝塔。")
        self.write("water.md", "云港水母展览周末开放。")
        return self.build()


class RetrievalTests(WorkspaceTests):
    def test_tfidf_weights_and_normalized_score(self):
        self.write("first.txt", "amber amber comet")
        self.write("second.txt", "comet")
        index = self.build()
        rare_idf = 1 + math.log(3 / 2)
        self.assertEqual(index.chunks[0].tf, {"amber": 2, "comet": 1})
        self.assertAlmostEqual(index.idf["comet"], 1.0)
        self.assertAlmostEqual(index.idf["amber"], rare_idf)
        score, _ = index.search("amber")[0]
        self.assertAlmostEqual(score, 2 * rare_idf / math.hypot(2 * rare_idf, 1))

    def test_cosine_identity_and_disjoint_terms(self):
        self.write("first.txt", "星桥列车")
        self.write("second.txt", "云港水母")
        matches = self.build().search("星桥列车", top_k=2, min_score=0)
        scores = {chunk.text: score for score, chunk in matches}
        self.assertAlmostEqual(scores["星桥列车"], 1.0)
        self.assertAlmostEqual(scores.get("云港水母", 0.0), 0.0)

    def test_bm25_term_frequency_and_length_normalization(self):
        self.write("first.txt", "amber amber comet")
        self.write("second.txt", "comet")
        score, _ = self.build().search("amber", method="bm25", min_score=0)[0]
        length_penalty = 1.5 * (0.25 + 0.75 * 3 / 2)
        self.assertAlmostEqual(score, math.log(2) * 2 * 2.5 / (2 + length_penalty))

    def test_relevant_passage_ranks_first_and_top_k_limits_results(self):
        index = self.travel_index()
        for method in METHODS:
            with self.subTest(method=method):
                matches = index.search("星桥列车换票", top_k=3, method=method, min_score=0)
                self.assertEqual(len(matches), 2)
                self.assertGreater(matches[0][0], matches[1][0])
                self.assertEqual(Path(matches[0][1].source).name, "tickets.txt")
                self.assertEqual(index.search("星桥列车换票", method=method), matches[:1])

    def test_threshold_includes_equal_score_and_rejects_lower_scores(self):
        index = self.travel_index()
        for method in METHODS:
            with self.subTest(method=method):
                matches = index.search("星桥列车换票", 3, method, 0)
                best = matches[0][0]
                self.assertEqual(index.search("星桥列车换票", 3, method, best), matches[:1])
                self.assertEqual(index.search("星桥列车换票", 3, method, best + 0.01), [])

    def test_empty_or_unrelated_queries_have_no_candidates(self):
        index = self.travel_index()
        for method in METHODS:
            for question in ("", "  ", "？！", "冰川气象"):
                with self.subTest(method=method, question=question):
                    self.assertEqual(index.search(question, method=method, min_score=0), [])


class PersistenceTests(WorkspaceTests):
    def test_json_round_trip_without_source_files(self):
        index = self.travel_index()
        expected = {method: index.search("星桥列车换票", 3, method, 0) for method in METHODS}
        index.save(self.snapshot)
        data = json.loads(self.snapshot.read_text(encoding="utf-8"))
        self.assertEqual(len(data["chunks"]), 3)
        for path in rag.document_paths(self.root):
            path.unlink()
        restored = rag.TfidfIndex.load(self.snapshot)
        self.assertEqual((restored.chunk_size, restored.overlap), (48, 8))
        for method in METHODS:
            self.assertEqual(restored.search("星桥列车换票", 3, method, 0), expected[method])

    def test_incremental_add_matches_full_build_before_and_after_reload(self):
        self.travel_index().save(self.snapshot)
        index = rag.TfidfIndex.load(self.snapshot)
        old_idf = index.idf["换票"]
        for method in METHODS:
            index.search("星桥列车换票", method=method)
            self.assertFalse(index.search("极光滑索", method=method))
        new_path = self.write("zipline.md", "极光滑索每次开放八分钟。")
        index.add_documents([new_path])
        self.assertGreater(index.idf["换票"], old_idf)
        index.save(self.snapshot)
        rebuilt = self.build()
        for candidate in (index, rag.TfidfIndex.load(self.snapshot)):
            for method in METHODS:
                with self.subTest(method=method, reloaded=candidate is not index):
                    best = candidate.search("极光滑索", method=method)[0][1]
                    self.assertIn("八分钟", best.text)
                    self.assertEqual(candidate.search("星桥列车换票", 3, method, 0),
                                     rebuilt.search("星桥列车换票", 3, method, 0))


class GenerationTests(unittest.TestCase):
    def test_heading_guides_extraction_and_citation_keeps_prompt_rank(self):
        chunks = [
            rag.Chunk("map.txt", 4, "云港位于东侧。", {}),
            rag.Chunk("panel.md", 7, "## 切换航线\n长按蓝色按钮三秒。屏幕亮度可以调节。", {}),
        ]
        prompt = rag.build_prompt("如何切换航线？", chunks)
        self.assertEqual(rag.mock_llm(prompt), "长按蓝色按钮三秒。 [2]")

    def test_overlapping_evidence_is_not_repeated(self):
        chunks = [rag.Chunk("port.md", number, "渡船每晚开行两班。", {}) for number in (1, 2)]
        self.assertEqual(rag.mock_llm(rag.build_prompt("渡船每晚几班？", chunks)),
                         "渡船每晚开行两班。 [1]")
        self.assertIn("不知道", rag.mock_llm(rag.build_prompt("冰川气象", chunks)))


class CliTests(WorkspaceTests):
    def cli(self, *args, expected_status=0):
        result = subprocess.run(
            [sys.executable, "-B", str(Path(rag.__file__).resolve()), *args],
            cwd=self.root, input="", capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, expected_status, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stdout + result.stderr

    def test_answer_shows_actual_prompt_and_maps_both_citations(self):
        self.write("cable.md", "缆车票价为三枚银币。检票口位于西侧。")
        self.write("ferry.txt", "渡船班次为每晚两班。驾驶室禁止入内。")
        self.build().save(self.snapshot)
        question = "缆车票价和渡船班次？"
        output = self.cli("answer", "--min-score", "0", "--show-prompt", question)
        preview, response = output.split("\n\n回答：")
        prompt = preview.split("\n", 1)[1]
        request = json.loads(prompt)
        self.assertIn("不知道", request["系统指令"])
        self.assertEqual(request["用户问题"], question)
        self.assertEqual(list(request["参考资料"]), ["[1]", "[2]"])
        self.assertTrue(response.startswith(rag.mock_llm(prompt)))
        for label, material in request["参考资料"].items():
            self.assertIn(material["原文"].split("。")[0] + "。 " + label, response)
            self.assertIn(f"{label} {material['出处']} · 片段 {material['片段']}", response)
        self.assertNotIn("驾驶室", response)

    def test_answer_refuses_before_generation_when_retrieval_is_empty(self):
        self.travel_index().save(self.snapshot)
        output = self.cli("answer", "--show-prompt", "冰川气象")
        self.assertIn("不知道", output)
        self.assertNotIn("系统指令", output)
        self.assertNotIn("[1]", output)

    def test_unknown_answer_and_threshold_refusal(self):
        self.travel_index().save(self.snapshot)
        for method in METHODS:
            with self.subTest(method=method):
                self.assertIn("不知道", self.cli("ask", "冰川气象", "--method", method))
                output = self.cli("ask", "星桥列车换票", "--method", method, "--min-score", "999")
                self.assertIn("不知道", output)
                self.assertNotIn("蓝塔", output)

    def test_blank_query_explains_what_to_enter(self):
        self.travel_index().save(self.snapshot)
        self.assertIn("问题不能为空", self.cli("ask", "  "))

    def test_empty_directory_does_not_create_index(self):
        output = self.cli("build", "--docs", ".", expected_status=2)
        self.assertIn("目录为空", output)
        self.assertFalse(self.snapshot.exists())

    def test_bad_files_are_skipped_and_good_file_remains_searchable(self):
        self.write("empty.md", "")
        self.write("blank.txt", "  \n")
        (self.root / "broken.txt").write_bytes(b"\xff\xfe\xfd")
        self.write("tickets.md", "星桥列车换票窗口在蓝塔。")
        output = self.cli("build", "--docs", ".")
        for name in ("empty.md", "blank.txt", "broken.txt"):
            self.assertIn(name, output)
        self.assertIn("不是 UTF-8", output)
        self.assertIn("空文件", output)
        self.assertEqual(len(rag.TfidfIndex.load(self.snapshot).chunks), 1)
        self.assertIn("蓝塔", self.cli("ask", "星桥列车换票"))

    def test_failed_add_preserves_saved_index(self):
        self.travel_index().save(self.snapshot)
        original = self.snapshot.read_bytes()
        (self.root / "broken.md").write_bytes(b"\xff")
        self.assertIn("不是 UTF-8", self.cli("add", "broken.md", expected_status=2))
        self.assertEqual(self.snapshot.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
