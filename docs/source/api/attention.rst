.. _apiattention:

Attention
=========

For framework integrations that already target FlashAttention-3 or FlashMLA
Python APIs, prefer the ``flash_attn_3`` or ``flash_mla`` wrapper packages
first. Use the MATE APIs below when wrapper coverage is not enough.

FMHA
----

.. currentmodule:: mate.mha_interface

.. autofunction:: flash_attn_with_kvcache
.. autofunction:: flash_attn_varlen_func


MLA
---

.. currentmodule:: mate.flashmla

.. autofunction:: get_mla_metadata
.. autofunction:: flash_mla_with_kvcache
