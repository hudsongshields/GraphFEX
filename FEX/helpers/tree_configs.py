from typing import List, Callable
from dataclasses import dataclass

from ..models.nodes import Node
from .operations import UNARY_OPS, BINARY_OPS

# API only allows access to tree configs
__all__ = [
    "get_tree_config",
]

# Tree Configuration Returns Parent Node
def depth_2_tree(sample_indices):
    leaf1 = Node(operation_type="leaf", leaf_idx=0, name="leaf1", operation=None)
    leaf2 = Node(operation_type="leaf", leaf_idx=1, name="leaf2", operation=None)
    branch1 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[1]], left=leaf1, name="branch1")
    branch2 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[2]], left=leaf2, name="branch2")
    parent_node = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[0]], left=branch1, right=branch2, name="parent_node")
    return parent_node

def ops_per_depth_2_tree():
    return [len(BINARY_OPS), len(UNARY_OPS), len(UNARY_OPS)]

"""
Depth 3 Tree with:
- 1 binary op at the root
- 2 binary ops at the first level
- 4 unary ops at the second level
- 4 leaf nodes at the third level
"""
def depth_3_leaves_4(sample_indices):
    
    leaf1 = Node(operation_type="leaf", leaf_idx=0, name="leaf1", operation=None)
    leaf2 = Node(operation_type="leaf", leaf_idx=1, name="leaf2", operation=None)
    leaf3 = Node(operation_type="leaf", leaf_idx=2, name="leaf3", operation=None)
    leaf4 = Node(operation_type="leaf", leaf_idx=3, name="leaf4", operation=None)

    l2_branch1 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[3]], left=leaf1, name="l2_branch1")
    l2_branch2 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[4]], left=leaf2, name="l2_branch2")
    l2_branch3 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[5]], left=leaf3, name="l2_branch3")
    l2_branch4 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[6]], left=leaf4, name="l2_branch4")

    l1_branch1 = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[1]], left=l2_branch1, right=l2_branch2, name="l1_branch1")
    l1_branch2 = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[2]], left=l2_branch3, right=l2_branch4, name="l1_branch2")

    parent_node = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[0]], left=l1_branch1, right=l1_branch2, name="parent_node")

    return parent_node

def ops_per_depth_3_leaves_4():
    return [len(BINARY_OPS), len(BINARY_OPS), len(BINARY_OPS), len(UNARY_OPS), len(UNARY_OPS), len(UNARY_OPS), len(UNARY_OPS)]


"""
Depth 3 Tree with:
- 1 binary op at the root
- 1 binary op and 1 unary op at the first level
- 2 unary ops and 1 leaf at the second level
- 2 leaf nodes at the third level
"""
def depth_3_partial(sampled_indices):
    
    leaf1 = Node(operation_type="leaf", leaf_idx=0, name="leaf1", operation=None)
    leaf2 = Node(operation_type="leaf", leaf_idx=1, name="leaf2", operation=None)
    leaf3 = Node(operation_type="leaf", leaf_idx=2, name="leaf3", operation=None)

    l2_branch1 = Node(operation_type="unary", operation=UNARY_OPS[sampled_indices[3]], left=leaf1, name="l2_branch1")
    l2_branch2 = Node(operation_type="unary", operation=UNARY_OPS[sampled_indices[4]], left=leaf2, name="l2_branch2")

    l1_branch1 = Node(operation_type="binary", operation=BINARY_OPS[sampled_indices[1]], left=l2_branch1, right=l2_branch2, name="l1_branch1")
    l1_branch2 = Node(operation_type="unary", operation=UNARY_OPS[sampled_indices[2]], left=leaf3, name="l1_branch2")

    parent_node = Node(operation_type="binary", operation=BINARY_OPS[sampled_indices[0]], left=l1_branch1, right=l1_branch2, name="parent_node")

    return parent_node

def ops_per_depth_3_partial():
    return [len(BINARY_OPS), len(BINARY_OPS), len(UNARY_OPS), len(UNARY_OPS), len(UNARY_OPS)]

"""
Depth 3 Tree:
- 1 unary op at the root
- 1 binary op at the first level
- 2 unary ops at the second level
- 2 leaf nodes
"""
def depth_3(sample_indices):
    leaf1 = Node(operation_type="leaf", leaf_idx=0, name="leaf1", operation=None)
    leaf2 = Node(operation_type="leaf", leaf_idx=1, name="leaf2", operation=None)

    l2_branch1 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[2]], left=leaf1, name="l2_branch1")
    l2_branch2 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[3]], left=leaf2, name="l2_branch2")

    l1_branch1 = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[1]], left=l2_branch1, right=l2_branch2, name="l1_branch1")

    parent_node = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[0]], left=l1_branch1, name="parent_node")

    return parent_node

def ops_per_depth_3():
    return [len(UNARY_OPS), len(BINARY_OPS), len(UNARY_OPS), len(UNARY_OPS)]

"""
Depth 4 Tree:
- 1 binary op at the root
- 2 unary ops at the first level
- 2 binary ops at the second level
- 4 unary ops at the third level
- 4 leaf ops at the fourth level
"""
def depth_4(sample_indices):
    leaf1 = Node(operation_type="leaf", leaf_idx=0, name="leaf1", operation=None)
    leaf2 = Node(operation_type="leaf", leaf_idx=1, name="leaf2", operation=None)
    leaf3 = Node(operation_type="leaf", leaf_idx=2, name="leaf3", operation=None)
    leaf4 = Node(operation_type="leaf", leaf_idx=3, name="leaf4", operation=None)

    l3_branch1 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[3]], left=leaf1, name="l3_branch1")
    l3_branch2 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[4]], left=leaf2, name="l3_branch2")
    l3_branch3 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[5]], left=leaf3, name="l3_branch3")
    l3_branch4 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[6]], left=leaf4, name="l3_branch4")

    l2_branch1 = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[1]], left=l3_branch1, right=l3_branch2, name="l2_branch1")
    l2_branch2 = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[2]], left=l3_branch3, right=l3_branch4, name="l2_branch2")

    l1_branch1 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[7]], left=l2_branch1, name="l1_branch1")
    l1_branch2 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[8]], left=l2_branch2, name="l1_branch2")

    parent_node = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[0]], left=l1_branch1, right=l1_branch2, name="parent_node")

    return parent_node

def ops_per_depth_4():
    return [
        len(BINARY_OPS),  # parent_node
        len(BINARY_OPS),  # l2_branch1
        len(BINARY_OPS),  # l2_branch2
        len(UNARY_OPS),   # l3_branch1
        len(UNARY_OPS),   # l3_branch2
        len(UNARY_OPS),   # l3_branch3
        len(UNARY_OPS),   # l3_branch4
        len(UNARY_OPS),   # l1_branch1
        len(UNARY_OPS),   # l1_branch2
    ]

def partial_depth_4_leaves_4(sample_indices):

    leaf1 = Node(operation_type="leaf", leaf_idx=0, name="leaf1", operation=None)
    leaf2 = Node(operation_type="leaf", leaf_idx=1, name="leaf2", operation=None)
    leaf3 = Node(operation_type="leaf", leaf_idx=2, name="leaf3", operation=None)
    leaf4 = Node(operation_type="leaf", leaf_idx=3, name="leaf4", operation=None)

    l3_branch1 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[3]], left=leaf1, name="l3_branch1")
    l3_branch2 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[4]], left=leaf2, name="l3_branch2")
    l3_branch3 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[5]], left=leaf3, name="l3_branch3")
    l3_branch4 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[6]], left=leaf4, name="l3_branch4")

    # Deep branch
    l2_branch1 = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[2]], left=l3_branch3, right=l3_branch4, name="l2_branch1")

    # Combine one unary branch with the deeper branch
    l1_branch1 = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[1]], left=l3_branch2, right=l2_branch1, name="l1_branch1")

    # Root combines shallow linear branch with nonlinear branch
    parent_node = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[0]], left=l3_branch1, right=l1_branch1, name="parent_node")

    return parent_node
def ops_per_partial_depth_4_leaves_4():
    return [len(BINARY_OPS), len(BINARY_OPS), len(BINARY_OPS), len(UNARY_OPS), len(UNARY_OPS), len(UNARY_OPS), len(UNARY_OPS)]


def depth_1(sample_indices):
    leaf1 = Node(operation_type="leaf", leaf_idx=0, name="leaf1", operation=None)
    parent_node = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[0]], left=leaf1, name="parent_node")
    return parent_node
def ops_per_depth_1():
    return [len(UNARY_OPS)]


def test_config(sample_indices):
    leaf1 = Node(operation_type="leaf", leaf_idx=0, name="leaf1", operation=None)
    leaf2 = Node(operation_type="leaf", leaf_idx=1, name="leaf2", operation=None)

    l2_branch1 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[3]], left=leaf1, name="l2_branch1")
    l2_branch2 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[2]], left=leaf2, name="l2_branch2")

    l1_node = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[1]], left=l2_branch1, right=l2_branch2, name="parent_node")

    parent_node = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[0]], left=l1_node, name="parent_node")

    return parent_node

def ops_per_test_config():
    return [len(UNARY_OPS), len(BINARY_OPS), len(UNARY_OPS), len(UNARY_OPS)]
    

@dataclass 
class TreeConfig:
    tree_func: Callable
    ops_per_node_func: Callable
    num_leaves:int

    @property
    def ops_per_node(self):
        return self.ops_per_node_func()

    def build_tree(self, sample_indices):
        return self.tree_func(sample_indices)

depth_1_tree_config = TreeConfig(tree_func=depth_1, ops_per_node_func=ops_per_depth_1, num_leaves=1)
depth_2_tree_config = TreeConfig(tree_func=depth_2_tree, ops_per_node_func=ops_per_depth_2_tree, num_leaves=2)
depth_3_tree_config = TreeConfig(tree_func=depth_3, ops_per_node_func=ops_per_depth_3, num_leaves=2)
depth_4_tree_config = TreeConfig(tree_func=depth_4, ops_per_node_func=ops_per_depth_4, num_leaves=4)
depth_3_leaves_4_config = TreeConfig(tree_func=depth_3_leaves_4, ops_per_node_func=ops_per_depth_3_leaves_4, num_leaves=4)
depth_4_partial_config = TreeConfig(tree_func=partial_depth_4_leaves_4, ops_per_node_func=ops_per_partial_depth_4_leaves_4, num_leaves=4)


def swarmalator_phase_tree(sample_indices):
    """Swarmalator phase interaction tree with 3 leaves.
    
    Leaf 0: theta difference (theta_j - theta_i)
    Leaf 1: x coordinate difference (x_j - x_i)  
    Leaf 2: y coordinate difference (y_j - y_i)
    """
    leaf1 = Node(operation_type="leaf", leaf_idx=0, name="leaf1", operation=None)
    leaf2 = Node(operation_type="leaf", leaf_idx=1, name="leaf2", operation=None)
    leaf3 = Node(operation_type="leaf", leaf_idx=2, name="leaf3", operation=None)

    l2_branch1 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[2]], left=leaf1, name="l2_branch1")
    l2_branch2 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[3]], left=leaf2, name="l2_branch2")
    l2_branch3 = Node(operation_type="unary", operation=UNARY_OPS[sample_indices[4]], left=leaf3, name="l2_branch3")

    l1_branch1 = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[1]], left=l2_branch2, right=l2_branch3, name="l1_branch1")

    parent_node = Node(operation_type="binary", operation=BINARY_OPS[sample_indices[0]], left=l2_branch1, right=l1_branch1, name="parent_node")

    return parent_node

def ops_per_swarmalator_phase():
    return [len(BINARY_OPS), len(BINARY_OPS), len(UNARY_OPS), len(UNARY_OPS), len(UNARY_OPS)]


swarmalator_phase_config = TreeConfig(tree_func=swarmalator_phase_tree, ops_per_node_func=ops_per_swarmalator_phase, num_leaves=3)


TREE_CONFIGS = {
    "depth_1_tree_config": depth_1_tree_config,
    "depth_2_tree_config": depth_2_tree_config,
    "depth_3_tree_config": depth_3_tree_config,
    "depth_4_tree_config": depth_4_tree_config,
    "depth_3_leaves_4_config": depth_3_leaves_4_config,
    "depth_3_partial_config": TreeConfig(tree_func=depth_3_partial, ops_per_node_func=ops_per_depth_3_partial, num_leaves=3),
    "depth_4_partial_config": depth_4_partial_config,
    "swarmalator_phase_config": swarmalator_phase_config,

    "test_config": TreeConfig(tree_func=test_config, ops_per_node_func=ops_per_test_config, num_leaves=2),
}


def get_tree_config(name: str):
    if name not in TREE_CONFIGS:
        raise KeyError(f"Unknown tree config name: {name}")
    return TREE_CONFIGS[name]
        