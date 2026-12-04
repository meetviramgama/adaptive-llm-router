"""
Adaptive LLM Routing Pipeline
-----------------------------

Flow:

                    USER QUERY
                        |
                        v
                 SEMANTIC CACHE
                   /        \
                HIT          MISS
                 |             |
                 v             v
             CACHE       COMPLEXITY ROUTER
                              |
                       +------+------+
                       |             |
                    SIMPLE        COMPLEX
                       |             |
                       v             v
                    20B          COMPRESS
                                     |
                                     v
                                   120B
                                     |
                                     v
                                   ANSWER
"""


import hashlib
import os
import re
import time
from dataclasses import dataclass


from groq_client import (
    generate,
    LOW_MODEL,
    HIGH_MODEL,
)


# ============================================================================
# CLASSIFIER
# ============================================================================

CLASSIFIER_SYSTEM = """
You are a strict query complexity classifier.

Classify the user's query into exactly one category:

SIMPLE
COMPLEX

SIMPLE means:
- Short factual questions
- Definitions
- Simple calculations
- Direct factual answers
- Basic knowledge questions

Examples:
What is Python?
What is the capital of France?
Who invented the telephone?
What is 2 + 2?
Define inflation.

COMPLEX means:
- Explanation
- Analysis
- Comparison
- Reasoning
- Strategy
- Recommendations
- Risks
- Multiple factors
- Cause and effect
- Detailed technical questions
- Step-by-step questions
- Evaluation

Examples:
Explain how transformers work.
Why does inflation affect interest rates?
Compare Docker and virtual machines.
Analyze the risks of prop trading.
Explain how gold prices are determined.
How can I optimize an LLM routing system?

IMPORTANT:
Return ONLY:

SIMPLE

or

COMPLEX
"""


# ============================================================================
# COMPRESSION
# ============================================================================

COMPRESSION_SYSTEM = """
You are a query compression assistant.

Convert the user's complex query into a precise structured brief.

Output ONLY:

INTENT: What exactly is being asked.
CONSTRAINTS: Important requirements or context.
OUTPUT: Expected answer format or depth.

Maximum 3 sentences.

Do NOT answer the question.
"""


# ============================================================================
# RESPONSE
# ============================================================================

@dataclass
class PipelineResponse:

    query: str

    answer: str

    complexity: str

    cache_hit: bool

    model_used: str

    classifier_s: float

    compress_s: float

    generation_s: float

    total_s: float

    input_tokens: int

    output_tokens: int

    compressed_query: str


# ============================================================================
# SEMANTIC CACHE
# ============================================================================

class SimpleCache:

    """
    Local semantic cache.

    Uses:
        sentence-transformers
        FAISS

    This avoids relying on a Groq embeddings endpoint.
    """

    def __init__(self, threshold: float = 0.85):

        self.threshold = threshold

        self.entries = []
        self._exact = {}

        self._ready = False
        self._backend = "none"

        self._model = None
        self._faiss = None
        self._np = None
        self._index = None

        self._init()


    # ------------------------------------------------------------------------
    # INITIALIZE
    # ------------------------------------------------------------------------

    def _init(self):

        try:

            import numpy as np
            import faiss

            self._np = np
            self._faiss = faiss

            dimension = 384

            self._index = faiss.IndexFlatIP(
                dimension
            )

            try:

                from sentence_transformers import SentenceTransformer

                print("Loading semantic embedding model...")

                self._model = SentenceTransformer(
                    "sentence-transformers/all-MiniLM-L6-v2"
                )

                self._backend = "sentence-transformer"

                print("Semantic cache ready (sentence-transformers).")

            except Exception as st_err:

                print(
                    f"sentence-transformers unavailable ({st_err}); "
                    "using lightweight FAISS n-gram cache."
                )

                self._backend = "ngram"
                self.threshold = min(self.threshold, 0.72)

            self._ready = True

        except Exception as e:

            print(
                f"Vector cache unavailable ({e}); "
                "using exact-match cache."
            )

            self._backend = "exact"
            self._ready = True


    # ------------------------------------------------------------------------
    # NORMALIZE / EMBEDDING
    # ------------------------------------------------------------------------

    def _normalize(self, text: str) -> str:

        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


    def _ngram_embed(self, text: str):

        np = self._np

        vec = np.zeros((1, 384), dtype=np.float32)

        norm_text = self._normalize(text)

        if not norm_text:

            return vec

        words = norm_text.split()

        tokens = list(words)
        tokens.extend(
            f"{words[i]}_{words[i + 1]}"
            for i in range(len(words) - 1)
        )

        padded = f" {norm_text} "
        tokens.extend(
            padded[i : i + 3]
            for i in range(max(0, len(padded) - 2))
        )

        for tok in tokens:

            digest = hashlib.blake2b(
                tok.encode("utf-8"),
                digest_size=8,
            ).digest()

            idx = int.from_bytes(digest[:4], "little") % 384
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[0, idx] += sign

        norm = float(np.linalg.norm(vec))

        if norm > 0.0:

            vec /= norm

        return vec


    def _embed(self, text: str):

        if not self._ready or self._backend == "exact":

            return None

        try:

            if self._backend == "sentence-transformer":

                vector = self._model.encode(
                    [text],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )

                return vector.astype(
                    self._np.float32
                )

            return self._ngram_embed(text)

        except Exception as e:

            print(
                f"Embedding error: {e}"
            )

            return None


    # ------------------------------------------------------------------------
    # LOOKUP
    # ------------------------------------------------------------------------

    def lookup(self, query: str):

        if not self._ready:

            return None

        key = self._normalize(query)

        if key in self._exact:

            return self._exact[key]

        if self._index is None or self._index.ntotal == 0:

            return None

        vector = self._embed(query)

        if vector is None:

            return None

        scores, indices = self._index.search(
            vector,
            1,
        )

        similarity = float(
            scores[0][0]
        )

        if similarity >= self.threshold:

            idx = int(
                indices[0][0]
            )

            if 0 <= idx < len(self.entries):

                return self.entries[idx][1]

        return None


    # ------------------------------------------------------------------------
    # STORE
    # ------------------------------------------------------------------------

    def store(
        self,
        query: str,
        answer: str,
    ):

        if not self._ready:

            return

        key = self._normalize(query)

        if key:

            self._exact[key] = answer

        if self._index is None:

            self.entries.append((query, answer))

            return

        vector = self._embed(query)

        if vector is None:

            return

        self._index.add(vector)

        self.entries.append(
            (
                query,
                answer,
            )
        )


    # ------------------------------------------------------------------------
    # CLEAR
    # ------------------------------------------------------------------------

    def clear(self):

        self._exact = {}
        self.entries = []

        if self._index is not None and self._faiss is not None:

            self._index = self._faiss.IndexFlatIP(
                384
            )


    # ------------------------------------------------------------------------
    # STATS
    # ------------------------------------------------------------------------

    def stats(self):

        return {
            "total_entries": len(
                self.entries
            ),
            "threshold": self.threshold,
            "ready": self._ready,
            "backend": self._backend,
        }


# ============================================================================
# PIPELINE
# ============================================================================

class Pipeline:

    def __init__(
        self,
        use_cache=True,
        use_compression=True,
    ):

        self.use_cache = use_cache

        self.use_compression = use_compression

        self.cache = (
            SimpleCache()
            if use_cache
            else None
        )


    # ========================================================================
    # DETERMINISTIC COMPLEXITY
    # ========================================================================

    def _obvious_complexity(
        self,
        query: str,
    ):

        q = query.lower().strip()

        complex_patterns = [

            "explain ",
            "explain how",
            "explain why",

            "why ",

            "how does ",
            "how do ",
            "how can ",
            "how is ",
            "how are ",

            "compare ",
            "comparison",

            "analyze ",
            "analysis",

            "evaluate ",
            "evaluation",

            "advantages",
            "disadvantages",

            "pros and cons",

            "risks of",
            "risk of",

            "impact of",
            "effects of",
            "causes of",

            "strategy",
            "strategies",

            "step by step",
            "step-by-step",

            "difference between",

            "versus",
            " vs ",

            "trade-off",
            "tradeoffs",
            "trade offs",

            "recommend ",
            "recommendation",

            "best approach",
            "best strategy",
        ]

        for pattern in complex_patterns:

            if pattern in q:

                return "COMPLEX"

        return None


    # ========================================================================
    # CLASSIFIER
    # ========================================================================

    def _classify(
        self,
        query: str,
    ):

        # ------------------------------------------------------------
        # First use deterministic routing
        # ------------------------------------------------------------

        obvious = self._obvious_complexity(
            query
        )

        if obvious:

            return obvious, 0.0


        # ------------------------------------------------------------
        # GPT-OSS-20B classifier
        # ------------------------------------------------------------

        start = time.perf_counter()

        response = generate(
            model=LOW_MODEL,

            prompt=query,

            system=CLASSIFIER_SYSTEM,

            max_tokens=256,

            temperature=0.0,

            reasoning_effort="low",
        )

        classifier_time = (
            time.perf_counter()
            - start
        )


        raw = (
            response.text
            .strip()
            .upper()
        )


        if raw.startswith("SIMPLE"):

            label = "SIMPLE"

        elif raw.startswith("COMPLEX"):

            label = "COMPLEX"

        else:

            match = re.search(
                r"\b(SIMPLE|COMPLEX)\b",
                raw,
            )

            if match:

                label = match.group(1)

            else:

                print(
                    f"[classifier] unparseable output: {raw!r}"
                )

                label = self._heuristic(query)


        return (
            label,
            classifier_time,
        )


    # ========================================================================
    # HEURISTIC FALLBACK
    # ========================================================================

    def _heuristic(
        self,
        query: str,
    ):

        return (
            "SIMPLE"
            if len(query.split()) <= 10
            else "COMPLEX"
        )


    # ========================================================================
    # COMPRESSION
    # ========================================================================

    def _compress(
        self,
        query: str,
    ):

        response = generate(

            model=LOW_MODEL,

            prompt=query,

            system=COMPRESSION_SYSTEM,

            max_tokens=512,

            temperature=0.2,

            reasoning_effort="low",
        )

        compressed = response.text.strip()

        is_complete = (
            response.finish_reason != "length"
            and len(compressed) >= 30
            and "INTENT:" in compressed
            and "OUTPUT:" in compressed
        )

        if not is_complete:

            print(
                f"[compress] incomplete brief "
                f"(finish_reason={response.finish_reason!r}): {compressed!r}"
            )

            return (
                "",
                response.wall_clock_s,
            )

        return (
            compressed,
            response.wall_clock_s,
        )


    # ========================================================================
    # ANSWER
    # ========================================================================

    def answer(
        self,
        query: str,
    ):

        total_start = time.perf_counter()


        # ====================================================================
        # CACHE
        # ====================================================================

        if self.use_cache and self.cache:

            cached = self.cache.lookup(
                query
            )

            if cached:

                total_time = (
                    time.perf_counter()
                    - total_start
                )

                return PipelineResponse(

                    query=query,

                    answer=cached,

                    complexity="CACHED",

                    cache_hit=True,

                    model_used="cache",

                    classifier_s=0.0,

                    compress_s=0.0,

                    generation_s=0.0,

                    total_s=round(
                        total_time,
                        3,
                    ),

                    input_tokens=0,

                    output_tokens=0,

                    compressed_query="",
                )


        # ====================================================================
        # CLASSIFICATION
        # ====================================================================

        complexity, classifier_s = (
            self._classify(query)
        )


        # ====================================================================
        # ROUTING
        # ====================================================================

        compressed_query = ""

        compress_s = 0.0

        generation_start = (
            time.perf_counter()
        )


        # --------------------------------------------------------------------
        # SIMPLE → GPT-OSS-20B
        # --------------------------------------------------------------------

        if complexity == "SIMPLE":

            response = generate(

                model=LOW_MODEL,

                prompt=query,

                system="""
You are a helpful assistant.

Answer the user's question directly,
accurately, and clearly.

For simple questions, keep the answer
concise and avoid unnecessary explanation.
""",

                max_tokens=1024,

                temperature=0.7,

                reasoning_effort="low",
            )


        # --------------------------------------------------------------------
        # COMPLEX → 20B COMPRESSION → 120B
        # --------------------------------------------------------------------

        else:

            if self.use_compression:

                compressed_query, compress_s = (
                    self._compress(query)
                )

                if compressed_query.strip():

                    prompt_for_high = (
                        compressed_query
                    )

                    high_system = """
You are a highly capable reasoning assistant.

The user query has been compressed into a
structured brief by a smaller model.

Use the compressed brief to understand the
original intent and provide a thorough,
accurate and useful answer.

Do not mention the compression process.
"""

                else:

                    prompt_for_high = query

                    high_system = """
You are a highly capable assistant.

Answer the user's question thoroughly,
accurately and clearly.
"""

            else:

                prompt_for_high = query

                high_system = """
You are a highly capable assistant.

Answer the user's question thoroughly,
accurately and clearly.
"""


            response = generate(

                model=HIGH_MODEL,

                prompt=prompt_for_high,

                system=high_system,

                max_tokens=2000,

                temperature=0.7,

                reasoning_effort="low",
            )


        # ====================================================================
        # TIMING
        # ====================================================================

        generation_s = (
            time.perf_counter()
            - generation_start
        )


        total_s = (
            time.perf_counter()
            - total_start
        )


        # ====================================================================
        # CACHE STORE
        # ====================================================================

        if (
            self.use_cache
            and self.cache
            and response.text
        ):

            self.cache.store(

                query,

                response.text,
            )


        # ====================================================================
        # RESPONSE
        # ====================================================================

        return PipelineResponse(

            query=query,

            answer=response.text,

            complexity=complexity,

            cache_hit=False,

            model_used=response.model,

            classifier_s=round(
                classifier_s,
                2,
            ),

            compress_s=round(
                compress_s,
                2,
            ),

            generation_s=round(
                generation_s,
                2,
            ),

            total_s=round(
                total_s,
                2,
            ),

            input_tokens=(
                response.prompt_eval_count
            ),

            output_tokens=(
                response.eval_count
            ),

            compressed_query=(
                compressed_query
            ),
        )