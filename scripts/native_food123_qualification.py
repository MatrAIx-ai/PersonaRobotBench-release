"""Exact123 potato qualification; every outcome comes from its own controls."""
import native_food121_qualification as common

SPEC = common.POTATO123
SCHEMA = SPEC.schema
SOURCE = SPEC.source
INPUT_TREES = SPEC.input_trees
INPUT_FILES = SPEC.input_files
PRODUCER_COMMIT = common.PRODUCER_COMMIT
DIAGNOSTIC_SHA256 = common.DIAGNOSTIC_SHA256
NATIVE_ARGS = common.NATIVE_ARGS
ROLES = common.ROLES

read = common.read
sha = common.sha
write_new = common.write_new
verify_files = common.verify_files
audit_actual = common.audit_actual

def input_inventory(root):
    return common.input_inventory(root, spec=SPEC)


def control_arguments(command, role):
    return common.control_arguments(command, role, spec=SPEC)


def control_record(directory, role, diagnostics):
    return common.control_record(directory, role, diagnostics, spec=SPEC)


def producer_root(manifest):
    return common.producer_root(manifest, spec=SPEC)


def build_manifest(producer, controls, diagnostics, *, recompute=True):
    return common.build_manifest(producer, controls, diagnostics, recompute=recompute, spec=SPEC)


def validate_manifest(path, *, runtime=None, source=None):
    return common.validate_manifest(path, runtime=runtime, source=source, spec=SPEC)


def prepare_qualified(path, destination, runtime, persona='A', *, source=None):
    return common.prepare_qualified(path, destination, runtime, persona, source=source, spec=SPEC)


if __name__ == '__main__':
    common.main(spec=SPEC)
