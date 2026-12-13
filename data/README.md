# Demo input formats

The bundled input is [the synthetic demo fixture](../demo/inputs.json).
The demo writes temporary Food.com-shaped recipe and review tables,
USDA-shaped ingredient tables, an RNI workbook, and a profile record
before invoking the source importers.

The [source registry](../config/sources.json) lists the paths and filenames
accepted by the import commands. The demo constructs its own registry in
the working directory and points it to the files generated from the fixture.
