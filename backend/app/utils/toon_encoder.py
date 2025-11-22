"""TOON (Token-Oriented Object Notation) encoder for agent outputs"""
from typing import Any, Dict, List, Union
import json
from datetime import datetime

class TOONEncoder:
    """Encoder for TOON format - compact, schema-aware format for LLMs"""
    
    @staticmethod
    def encode_value(value: Any) -> str:
        """Encode a single value to TOON format"""
        if value is None:
            return ''
        elif isinstance(value, bool):
            return str(value).lower()
        elif isinstance(value, (int, float)):
            return str(value)
        elif isinstance(value, datetime):
            return value.isoformat()
        elif isinstance(value, str):
            # Escape quotes and handle special characters
            if ',' in value or '\n' in value or '"' in value:
                return f'"{value.replace('"', '\\"')}"'
            return value
        elif isinstance(value, (list, dict)):
            return json.dumps(value, default=str)
        else:
            return str(value)
    
    @staticmethod
    def encode_array(
        name: str,
        data: List[Dict],
        fields: List[str] = None,
        use_tabs: bool = False
    ) -> str:
        """
        Encode array of objects to TOON format.
        
        Format: arrayName[count]{field1,field2,field3}:
          value1,value2,value3
          value1,value2,value3
        """
        if not data:
            return f"{name}[0]{{}}:"
        
        # Determine fields
        if fields is None:
            if isinstance(data[0], dict):
                fields = list(data[0].keys())
            else:
                fields = []
        
        # Build header
        delimiter = '\t' if use_tabs else ','
        header = f"{name}[{len(data)}]{{{','.join(fields)}}}:"
        
        # Build rows
        rows = []
        for item in data:
            if isinstance(item, dict):
                values = [TOONEncoder.encode_value(item.get(field, '')) for field in fields]
            else:
                values = [TOONEncoder.encode_value(item)]
            rows.append(delimiter.join(values))
        
        return header + '\n' + '\n'.join(f"  {row}" for row in rows)
    
    @staticmethod
    def encode_object(name: str, data: Dict, use_tabs: bool = False) -> str:
        """
        Encode object to TOON format.
        
        Format: objectName{field1,field2,field3}:
          value1,value2,value3
        """
        if not data:
            return f"{name}{{}}:"
        
        fields = list(data.keys())
        delimiter = '\t' if use_tabs else ','
        
        header = f"{name}{{{','.join(fields)}}}:"
        values = [TOONEncoder.encode_value(data.get(field, '')) for field in fields]
        row = delimiter.join(values)
        
        return header + '\n' + f"  {row}"
    
    @staticmethod
    def encode(data: Any, name: str = "data", use_tabs: bool = False) -> str:
        """Encode data to TOON format (auto-detect type)"""
        if isinstance(data, list):
            if data and isinstance(data[0], dict):
                return TOONEncoder.encode_array(name, data, use_tabs=use_tabs)
            else:
                # Simple array
                return TOONEncoder.encode_array(name, [{'value': v} for v in data], ['value'], use_tabs=use_tabs)
        elif isinstance(data, dict):
            return TOONEncoder.encode_object(name, data, use_tabs=use_tabs)
        else:
            # Primitive value
            return f"{name}:\n  {TOONEncoder.encode_value(data)}"

