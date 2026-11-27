"""
FragmentForest manages a hierarchical (tree-like) collection of fragments.
It maintains fragment relationships (parent-child or sequential siblings) and is
used for visualization. C code is generated from the CFG itself (see
`src/core/cfg/codegen.py`)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Iterator, TYPE_CHECKING, Literal, Set
from loguru import logger

from src.core.nodes.cfg_basic_block_node import CFGBasicBlockNode
from src.config.config import config
if TYPE_CHECKING:
    from src.core.fragments.cfg_fragment import Fragment
    from src.core.cfg.cfg import CFG 


__author__ = "Vladimir Azarov"
__email__ = "azarov.swe@gmail.com"
__version__ = "1.0.0"
__license__ = "MIT"

@dataclass
class _FragmentTreeNode:
    """Internal representation of a node in the FragmentForest tree"""
    fragment_id: int
    parent_id: Optional[int] = None
    child_ids: List[int] = field(default_factory=list) 

@dataclass
class FragmentForest:
    """
    Manages a hierarchical (multi-child tree) collection of Fragments
    Maintains ordered relationships between nested children and sequential roots/siblings

    Attributes:
        _nodes: Dictionary mapping fragment IDs to their _FragmentTreeNode
        _roots: List of root fragment IDs, maintaining insertion order
        _fragments: Dictionary mapping fragment IDs to Fragment objects
        _cfg: Optional[CFG] = None 
    """
    _nodes: Dict[int, _FragmentTreeNode] = field(default_factory=dict)
    _roots: List[int] = field(default_factory=list)
    _fragments: Dict[int, Fragment] = field(default_factory=dict)
    _cfg: Optional[CFG] = None 

    def set_cfg_reference(self, cfg: CFG) -> None:
        """Sets the reference to the main CFG object"""
        self._cfg = cfg

    def _ensure_node_exists(self, frag_id: int):
        """Creates a _FragmentTreeNode if it doesn't exist"""
        if frag_id not in self._nodes:
            self._nodes[frag_id] = _FragmentTreeNode(fragment_id=frag_id)

    def add_fragment(self, fragment: Fragment, nest: bool, origin_fragment_id: Optional[int],
                     position: Literal['before', 'after'] = 'after') -> None:
        """
        Adds a fragment relative to another, preserving order

        Args:
            fragment: The Fragment object to add
            nest: True to add as a nested child, False for sibling/root insertion
            origin_fragment_id: ID of the fragment to add relative to. If None, add as a root
            position: If nest=False or origin_fragment_id=None, specifies order ('before'/'after')
        """
        frag_id = fragment.fragment_id
        self._fragments[frag_id] = fragment
        self._ensure_node_exists(frag_id)
        new_node = self._nodes[frag_id]

        if origin_fragment_id is None:
            # Adding as a root
            if frag_id in self._roots:
                if config.developer_options.log_fragment_forest:
                    logger.warning(f"Fragment {frag_id} is already a root. Ignoring add root request.")
                return
            insert_idx = 0 if position == 'before' and self._roots else len(self._roots)
            if position == 'before' and self._roots:
                insert_idx = 0
            elif position == 'after':
                insert_idx = len(self._roots)
            else: 
                insert_idx = 0
            self._roots.insert(insert_idx, frag_id)
            new_node.parent_id = None
            if config.developer_options.log_fragment_forest:
                logger.debug(f"Added fragment {frag_id} as a root at index {insert_idx}.")
            return

        # Adding relative to an existing fragment
        self._ensure_node_exists(origin_fragment_id)
        origin_node = self._nodes[origin_fragment_id]

        if nest:
            # Nested insertion: New fragment B becomes a child of origin A.
            # Origin A is the parent
            parent_id = origin_fragment_id 
            if config.developer_options.log_fragment_forest:
                logger.debug(f"Attempting nested insertion of {frag_id}(B) as child of {origin_fragment_id}(A).")

            # Ensure parent node (origin) exists
            self._ensure_node_exists(parent_id)
            parent_node = self._nodes[parent_id]

            new_node.parent_id = parent_id

            # Add the new fragment ID to the parent's ordered child list based on position
            if position == 'before':
                parent_node.child_ids.insert(0, frag_id)
                if config.developer_options.log_fragment_forest:
                    logger.debug(f"Added {frag_id}(B) as the *first* child of {parent_id}(A). Children: {parent_node.child_ids}")
            else: # Default to 'after' or append if position is invalid
                parent_node.child_ids.append(frag_id)
                if config.developer_options.log_fragment_forest:
                    logger.debug(f"Added {frag_id}(B) as the *last* child of {parent_id}(A). Children: {parent_node.child_ids}")

        else:
            # Sequential insertion: Add as sibling before/after origin, mirroring previous logic
            target_sibling_id = origin_fragment_id
            parent_id = origin_node.parent_id

            if parent_id is not None:
                # Origin has a parent: insert into parent's ordered child list
                if parent_id not in self._nodes:
                    if config.developer_options.log_fragment_forest:
                        logger.error(f"Parent node {parent_id} not found for origin {origin_fragment_id}. Cannot insert sequentially.")
                    return 
                parent_node = self._nodes[parent_id]
                siblings = parent_node.child_ids
                try:
                    idx = siblings.index(target_sibling_id)
                    insert_idx = idx if position == 'before' else idx + 1
                    siblings.insert(insert_idx, frag_id)
                    # Explicitly set parent for the new node
                    new_node.parent_id = parent_id
                    if config.developer_options.log_fragment_forest:
                        logger.debug(f"Fragment {frag_id} added as sibling {position} {target_sibling_id} under {parent_id} at index {insert_idx}. Children: {siblings}")
                except ValueError:
                    # Fallback if target sibling isn't found
                    if config.developer_options.log_fragment_forest:
                        logger.error(f"Target sibling {target_sibling_id} not found in parent {parent_id}'s children list {siblings}. Appending {frag_id} at end.")
                    siblings.append(frag_id)
                    new_node.parent_id = parent_id 
            else:
                # Origin is a root: insert into the root list
                try:
                    root_idx = self._roots.index(target_sibling_id)
                    insert_idx = root_idx if position == 'before' else root_idx + 1
                    self._roots.insert(insert_idx, frag_id)
                    # Explicitly set parent to None for the new root node
                    new_node.parent_id = None
                    if config.developer_options.log_fragment_forest:
                        logger.debug(f"Fragment {frag_id} added as root sibling {position} {target_sibling_id} at index {insert_idx}. Roots: {self._roots}")
                except ValueError:
                    # target root isn't found
                    if config.developer_options.log_fragment_forest:
                        logger.error(f"Root sibling {target_sibling_id} not found in roots list {self._roots}. Appending {frag_id} at end.")
                    self._roots.append(frag_id)
                    new_node.parent_id = None 

    def get_fragment(self, frag_id: int) -> Optional[Fragment]:
        return self._fragments.get(frag_id)

    def get_children(self, frag_id: int) -> List[Fragment]:
        """
        Returns an ordered list of child fragments for a given fragment ID
        """
        children: List[Fragment] = []
        if frag_id in self._nodes:
            node = self._nodes[frag_id]
            for child_id in node.child_ids:
                child_frag = self.get_fragment(child_id)
                if child_frag:
                    children.append(child_frag)
        return children

    def is_root(self, frag_id: int) -> bool:
        return frag_id in self._roots

    def traverse(self) -> Iterator[Fragment]:
        """
        Performs a depth-first traversal (pre-order) of the forest
        Visits node, then traverses children in order
        """
        visited: Set[int] = set()
        for root_id in self._roots:
            if root_id not in visited:
                stack: List[int] = [root_id]
                while stack:
                    current_frag_id = stack.pop() 
                    if current_frag_id not in visited and current_frag_id in self._nodes:
                        visited.add(current_frag_id)
                        fragment = self.get_fragment(current_frag_id)
                        if fragment:
                            yield fragment 

                        # Push children onto stack in reverse order for correct DFS visit order
                        node = self._nodes[current_frag_id]
                        for child_id in reversed(node.child_ids):
                            if child_id not in visited:
                                stack.append(child_id)

    def is_descendant(self, potential_descendant_id: int, ancestor_id: int) -> bool:
        """
        Checks if potential_descendant_id is a descendant of ancestor_id by traversing up the parent links
        """
        if potential_descendant_id == ancestor_id:
            return False
        if potential_descendant_id not in self._nodes or ancestor_id not in self._nodes:
            return False

        current_id: Optional[int] = potential_descendant_id
        # Prevent cycles in parent chain
        visited_asc = {current_id} 
        while current_id is not None:
            node = self._nodes[current_id]
            parent_id = node.parent_id
            if parent_id == ancestor_id:
                return True
            # Reached a root
            if parent_id is None:
                break 
            if parent_id in visited_asc:
                if config.developer_options.log_fragment_forest:
                    logger.warning(f"Cycle detected in parent chain for fragment {potential_descendant_id} at node {parent_id}. Stopping descendant check.")
                break
            visited_asc.add(parent_id)
            current_id = parent_id
        return False

    def update_fragment_related_nodes(self, deleted_node: CFGBasicBlockNode) -> None:
        """Removes references to a deleted CFG node from all fragments"""
        for fragment in self._fragments.values():
            if fragment.entry_node == deleted_node:
                fragment.entry_node = None
            if fragment.exit_node == deleted_node:
                fragment.exit_node = None
            if getattr(fragment, 'body_node', None) == deleted_node:
                fragment.body_node = None # type: ignore[assignment]
            if getattr(fragment, 'true_branch_node', None) == deleted_node:
                fragment.true_branch_node = None # type: ignore[assignment]
            if getattr(fragment, 'false_branch_node', None) == deleted_node:
                fragment.false_branch_node = None # type: ignore[assignment]
            if getattr(fragment, 'break_node', None) == deleted_node:
                fragment.break_node = None # type: ignore[assignment]