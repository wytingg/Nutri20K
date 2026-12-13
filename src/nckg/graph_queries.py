from __future__ import annotations

from pathlib import Path
from urllib.parse import quote, unquote

import pyarrow.parquet as pq
from pyoxigraph import NamedNode, Quad, Store

from .validate_graph import EDGE_FILES, edge_path


ENTITY = "urn:nckg:entity:"
RELATION = "urn:nckg:relation:"
PREFIX = f"PREFIX nckg: <{RELATION}>"


def _entity(node_id: str) -> NamedNode:
    return NamedNode(ENTITY + quote(node_id, safe=":"))


def _ingredient_values(names) -> str:
    return " ".join(str(_entity("ingredient:" + name)) for name in sorted(set(names)))


class GraphQueries:
    def __init__(self, graph_dir: Path, store_dir: Path | None = None):
        if store_dir is not None and store_dir.exists():
            raise FileExistsError(f"Choose a new RDF index directory: {store_dir}")
        store = Store(store_dir)
        predicates = {relation: NamedNode(RELATION + relation) for relation in EDGE_FILES}

        def quads():
            for relation, predicate in predicates.items():
                parquet = pq.ParquetFile(edge_path(graph_dir, relation))
                for batch in parquet.iter_batches(columns=["head_id", "tail_id"]):
                    columns = batch.to_pydict()
                    for head, tail in zip(columns["head_id"], columns["tail_id"]):
                        yield Quad(_entity(head), predicate, _entity(tail))

        try:
            if store_dir is None:
                store.extend(quads())
            else:
                store.bulk_extend(quads())
            self.store = store
        finally:
            del store

    def recipes(self, likes, dislikes) -> list[int]:
        excluded = _ingredient_values(dislikes)
        preferred = _ingredient_values(likes)
        like_clause = (
            f"FILTER EXISTS {{ VALUES ?like {{ {preferred} }} ?recipe nckg:hasIngredient ?like . }}"
            if preferred else ""
        )
        dislike_clause = (
            f"FILTER NOT EXISTS {{ VALUES ?bad {{ {excluded} }} ?recipe nckg:hasIngredient ?bad . }}"
            if excluded else ""
        )
        query = f"""{PREFIX}
        SELECT DISTINCT ?recipe WHERE {{
          {{ SELECT DISTINCT ?recipe WHERE {{
             VALUES ?likeSeed {{ {preferred} }}
             ?recipe nckg:hasIngredient ?likeSeed .
          }} }}
          FILTER EXISTS {{ ?recipe nckg:hasNutrient ?nutrient . }}
          {like_clause}
          {dislike_clause}
        }}"""
        if not preferred:
            query = f"""{PREFIX}
            SELECT DISTINCT ?recipe WHERE {{
              ?recipe nckg:hasIngredient ?ingredient .
              FILTER EXISTS {{ ?recipe nckg:hasNutrient ?nutrient . }}
              {dislike_clause}
            }}"""
        return sorted(int(row["recipe"].value.rsplit(":", 1)[1]) for row in self.store.query(query))

    def neighbors(self, ingredients, dislikes) -> list[tuple[str, str, str]]:
        sources = _ingredient_values(ingredients)
        excludes = ", ".join(str(_entity("ingredient:" + name)) for name in sorted(set(dislikes)))
        exclusion = f"FILTER (?tail NOT IN ({excludes}))" if excludes else ""
        query = f"""{PREFIX}
        SELECT DISTINCT ?head ?relation ?tail WHERE {{
          VALUES ?head {{ {sources} }}
          VALUES ?relation {{ nckg:complements nckg:cooccursWith }}
          ?head ?relation ?tail .
          {exclusion}
        }}"""
        return [
            (
                unquote(row["head"].value.removeprefix(ENTITY + "ingredient:")),
                row["relation"].value.removeprefix(RELATION),
                unquote(row["tail"].value.removeprefix(ENTITY + "ingredient:")),
            )
            for row in self.store.query(query)
        ]
