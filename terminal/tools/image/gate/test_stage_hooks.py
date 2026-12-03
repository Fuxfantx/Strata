"""tools/image/gate/test_stage_hooks.py - TEST-ONLY: stage_hooks.py on a fake sd.cpp tree that holds only the lines it
edits: every hook lands once, the token-id dump sits right before LLMEmbedder's text-encoder call, a second run changes
nothing.

    python -m pytest tools/image/gate/test_stage_hooks.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_hooks as S  # noqa: E402

FILES = {
    "core/rng_philox.hpp": "#include <vector>\nstruct R {\n" + S.NOISE_OLD + "        return {};\n    }\n};\n",
    "pipeline/image.cpp": ('#include "core/rng.hpp"\n'
                           "        auto cond                        = sd->get_learned_condition(condition_params);\n"
                           "            sd::Tensor<float> noise = sd::randn_like<float>(latents.init_latent, sd->rng);\n"
                           "                sd::Tensor<float> image = sd->decode_first_stage(final_latents[i]);\n"),
    "pipeline/diffusion_engine.cpp": ('#include "core/rng.hpp"\n'
                                      "            auto output_opt = work_diffusion_model->compute(n_threads, diffusion_params);\n"
                                      "            if (output_opt.empty()) {\n"
                                      "    auto latents                      = first_stage_model->diffusion_to_vae_latents(x);\n"),
    "conditioning/conditioner.hpp": ('#include "core/util.h"\n'
                                     "        auto hidden_states = llm->compute(n_threads,\n"
                                     "                                          input_ids,\n"
                                     "                                          sd::Tensor<float>(),\n"
                                     + S.TE_CALL),
    "model/diffusion/qwen_image_2_1.hpp": ('#include "model/diffusion/qwen_image.hpp"\n'
                                           "                pe_data          = finish_rope_pe(std::move(embedding));\n"),
    "model/diffusion/qwen_image_2_1_native.hpp": "            std::vector<float> pe_all = finish_rope_pe(std::move(emb));\n",
}


class StageHooks(unittest.TestCase):
    def run_hooks(self, src: Path, dst: Path):
        old = sys.argv
        sys.argv = ["stage_hooks.py", str(src), str(dst)]
        try:
            S.main()
        finally:
            sys.argv = old
