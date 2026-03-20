"""
ClinicalLens — Entity Highlighting Component
Generates HTML with colored badges for clinical entities.
"""
import re


def highlight_entities(text: str, entities: list, show_negated: bool = True) -> str:
    """
    Wraps entity spans in HTML spans with CSS classes.
    Entities are sorted by start index to prevent overlapping issues.
    """
    if not entities:
        return text

    # Sort entities by start position
    sorted_entities = sorted(entities, key=lambda e: e.start)
    
    # Filter negated if requested
    if not show_negated:
        sorted_entities = [e for e in sorted_entities if not e.negated]
    
    html = ""
    last_idx = 0
    
    for ent in sorted_entities:
        # Avoid overlapping if something went wrong in NER
        if ent.start < last_idx:
            continue
            
        # Add plain text before the entity
        html += text[last_idx:ent.start].replace("\n", "<br>")
        
        # Determine CSS class
        css_class = f"entity-{ent.label}"
        if ent.negated:
            css_class = "entity-NEGATED"
            
        # Determine tooltip text
        tooltip = f"{ent.label}"
        if ent.umls_id:
            tooltip += f" | UMLS: {ent.umls_id}"
            if ent.umls_name: tooltip += f" ({ent.umls_name})"
        if ent.negated:
            tooltip = f"NEGATED: {tooltip}"
            
        # Add entity span
        html += f'<span class="{css_class}" title="{tooltip}">{text[ent.start:ent.end]}</span>'
        last_idx = ent.end
        
    # Append remaining text
    html += text[last_idx:].replace("\n", "<br>")
    
    return html
