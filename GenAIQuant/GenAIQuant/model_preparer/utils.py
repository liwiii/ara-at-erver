# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
#
# License: LA_OPT_Online Code Hosting NXP_Software_License
# See the LICENSE for more details.
#
# NXP Proprietary. This software is owned or controlled by NXP and may only be used strictly
# in accordance with the applicable license terms. By expressly accepting
# such terms or by downloading, installing, activating and/or otherwise using
# the software, you are agreeing that you have read, and that you agree to
# comply with and are bound by, such license terms. If you do not agree to be
# bound by the applicable license terms, then you may not retain, install,
# activate or otherwise use the software.

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.export import ExportedProgram
    from torch.fx.node import Node


class ModelType(Enum):
    LLM = 1
    VLM = 2


class NodeTypes(str, Enum):
    FUNCTION = "call_function"
    MODULE = "call_module"
    PLACEHOLDER = "placeholder"
    OUTPUT = "output"


def normalize_name(name: str) -> str:
    return "p_" + name.replace(".", "_")


def _get_weight_node(input_nodes: list["Node"], xm: "ExportedProgram") -> "Node":
    """
    Identifies the weight tensor node from a list of argument nodes.

    Args:
        input_nodes (list[Node]): A list of input nodes to search for the weight tensor.
        xm (ExportedProgram): The exported PyTorch model containing graph signature.

    Returns
        Node: The node representing the weight tensor.

    Raises:
        AssertionError: If the input list does not contain exactly two nodes.
        ValueError: If neither of the input nodes is a parameter node.

    Process:
    1. Assumes two input nodes
    2. Checks if either node is in the graph signature's inputs_to_parameters
    3. Returns the first node found to be a parameter node

    Note:
        - Used in graph manipulation for identifying weight tensors
        - Expects a specific input structure
    """
    assert len(input_nodes) == 2, "Assumes only two inputs, out of which 1 is a weight"
    a, b = input_nodes
    if a.name in xm.graph_signature.inputs_to_parameters:
        return a
    elif b.name in xm.graph_signature.inputs_to_parameters:
        return b

    raise ValueError("Neither Arguements nodes of weight tensors")


def _get_comp_nodes(input_nodes: list["Node"], xm: "ExportedProgram") -> "Node":
    nodes = []
    for node in input_nodes:
        if node.name in xm.graph_signature.inputs_to_parameters:
            continue
        nodes.append(node)
    return nodes
