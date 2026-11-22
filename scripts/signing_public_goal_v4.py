"""Project only declared public goal fields, never evaluation provenance/recipes."""
import copy
FIELDS=('language','gloss','variant','manual_terms','all_terms_required','nonmanual_required','nonmanual_basis','segmentation','thresholds')
def public_goal(contract):
 result={k:copy.deepcopy(contract[k]) for k in FIELDS}
 result['meaning']='Public authored robot manual task tolerances; not reference motion, motor targets, control outcomes or evaluator answers. Body axes: forward,left,up. Palm axes: radial toward thumb,distal toward fingers,palmar calibrated by anatomy. Hand participation is specified by manual_terms for the selected task.'
 return result
