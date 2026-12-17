import sys
sys.path.append("/home/boarduser/liwiii/ara-rt-r3.0-linux-aarch64/aarch64/include")
# sys.path.append("/usr/share/ara2")

from pathlib import Path
import dvapi
from dvapi import DVSession, DVTensor

llm_path = Path("/home/boarduser/liwiii/ara_dvm/llm/model.dvm")

# 1. 指定动态量化语言模型类型
options = dvapi.DVModelLoadOptions.model_load_option(
    model_name="llm_model",
    priority=dvapi.dv_model_priority_level.DV_MODEL_PRIORITY_LEVEL_DEFAULT,
    cache=False,
    model_async=False,
    model_type=dvapi.dv_model_type.DV_MODEL_TYPE_ARA2_LLM_DYN_V2,
    send_model_filepath_to_proxy=True
)

# 2. 创建 endpoint group，即使只有一颗 DNPU
ret, connection = DVSession.create_via_unix_socket("/var/run/proxy.sock")
assert ret.value == 0, "create_via_unix_socket FAIL."
with connection as conn:
    ret, connected_endpoints = conn.get_endpoint_list()
    assert ret.value == 0, "get_endpoint_list FAIL."
    ep_list = [connected_endpoints[0]]

    if hasattr(conn, "endpoint_create_group"):
        llm_endpoint = conn.endpoint_create_group(ep_list)
    else:
        raw_eps = [ep._endpoint for ep in ep_list]

        ret, ep_group = dvapi.dv_endpoint_create_group(
            conn._session, raw_eps, len(raw_eps)
        )
        assert ret.value == 0, f"create group FAIL ({ret.value})"

        llm_endpoint = dvapi.DVEndpoint(ep_group[0])

    # 3. 使用带 options 的接口加载
    ret, llm_model = conn.load_model_from_file_with_options(
        llm_endpoint,
        str(llm_path),
        options=options,
    )

    print("LLM load status:", ret)
    assert ret.value == 0, f"LLM load FAIL ({ret.value})"
