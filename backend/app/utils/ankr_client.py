"""Ankr RPC Client - Real on-chain data for BTC and ETH.

Uses Ankr multichain RPC endpoints for real blockchain metrics:
- BTC: hash rate, mining info, network info
- ETH: gas price, block data, network stats
"""
import requests
import os
from typing import Dict, Optional, List
from datetime import datetime
import json


class AnkrClient:
    """Client for Ankr RPC endpoints providing real on-chain data."""
    
    # Ankr RPC endpoints
    BTC_RPC = "https://rpc.ankr.com/btc"
    ETH_RPC = "https://rpc.ankr.com/eth"
    
    def __init__(self, api_key: str = None):
        """Initialize Ankr client with API key."""
        self.api_key = api_key or os.getenv(
            "ANKR_API_KEY", 
            "c84dd4e811bda5c5cc2569a3dfd07d1925285b7d1d050a757a48dcc2b8c10a5e"
        )
        
        # Build authenticated URLs
        self.btc_url = f"{self.BTC_RPC}/{self.api_key}"
        self.eth_url = f"{self.ETH_RPC}/{self.api_key}"
    
    def _make_btc_request(self, method: str, params: list = None) -> Dict:
        """Make RPC request to Bitcoin endpoint."""
        payload = {
            "jsonrpc": "1.0",
            "id": "ankr",
            "method": method,
            "params": params or []
        }
        
        try:
            response = requests.post(
                self.btc_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            if "error" in data and data["error"]:
                print(f"BTC RPC Error: {data['error']}")
                return {"error": data["error"]}
            
            return data.get("result", {})
            
        except Exception as e:
            print(f"BTC RPC request failed: {e}")
            return {"error": str(e)}
    
    def _make_eth_request(self, method: str, params: list = None) -> Dict:
        """Make RPC request to Ethereum endpoint."""
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params or []
        }
        
        try:
            response = requests.post(
                self.eth_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            if "error" in data:
                print(f"ETH RPC Error: {data['error']}")
                return {"error": data["error"]}
            
            return data.get("result", {})
            
        except Exception as e:
            print(f"ETH RPC request failed: {e}")
            return {"error": str(e)}
    
    # ============ Bitcoin Methods ============
    
    def get_btc_network_hash_rate(self, nblocks: int = 120) -> Dict:
        """
        Get Bitcoin network hash rate.
        
        Args:
            nblocks: Number of blocks to average over (default 120 = ~20 hours)
        
        Returns:
            Hash rate in hashes per second
        """
        result = self._make_btc_request("getnetworkhashps", [nblocks])
        
        if isinstance(result, (int, float)):
            # Convert to EH/s for readability
            eh_per_s = result / 1e18
            return {
                "hash_rate_raw": result,
                "hash_rate_eh_s": round(eh_per_s, 2),
                "unit": "EH/s",
                "blocks_averaged": nblocks,
                "timestamp": datetime.now().isoformat()
            }
        
        return {"error": "Failed to get hash rate", "raw": result}
    
    def get_btc_mining_info(self) -> Dict:
        """Get Bitcoin mining information including difficulty."""
        result = self._make_btc_request("getmininginfo")
        
        if isinstance(result, dict) and "error" not in result:
            return {
                "blocks": result.get("blocks"),
                "difficulty": result.get("difficulty"),
                "difficulty_t": round(result.get("difficulty", 0) / 1e12, 2),  # In trillions
                "networkhashps": result.get("networkhashps"),
                "pooledtx": result.get("pooledtx"),
                "chain": result.get("chain"),
                "timestamp": datetime.now().isoformat()
            }
        
        return result
    
    def get_btc_blockchain_info(self) -> Dict:
        """Get Bitcoin blockchain information."""
        result = self._make_btc_request("getblockchaininfo")
        
        if isinstance(result, dict) and "error" not in result:
            return {
                "chain": result.get("chain"),
                "blocks": result.get("blocks"),
                "headers": result.get("headers"),
                "bestblockhash": result.get("bestblockhash"),
                "difficulty": result.get("difficulty"),
                "mediantime": result.get("mediantime"),
                "verification_progress": result.get("verificationprogress"),
                "pruned": result.get("pruned"),
                "size_on_disk": result.get("size_on_disk"),
                "timestamp": datetime.now().isoformat()
            }
        
        return result
    
    def get_btc_network_info(self) -> Dict:
        """Get Bitcoin network information."""
        result = self._make_btc_request("getnetworkinfo")
        
        if isinstance(result, dict) and "error" not in result:
            return {
                "version": result.get("version"),
                "subversion": result.get("subversion"),
                "protocolversion": result.get("protocolversion"),
                "connections": result.get("connections"),
                "connections_in": result.get("connections_in"),
                "connections_out": result.get("connections_out"),
                "networkactive": result.get("networkactive"),
                "relayfee": result.get("relayfee"),
                "timestamp": datetime.now().isoformat()
            }
        
        return result
    
    def get_btc_mempool_info(self) -> Dict:
        """Get Bitcoin mempool information."""
        result = self._make_btc_request("getmempoolinfo")
        
        if isinstance(result, dict) and "error" not in result:
            return {
                "loaded": result.get("loaded"),
                "size": result.get("size"),  # Number of transactions
                "bytes": result.get("bytes"),  # Total size in bytes
                "usage": result.get("usage"),  # Memory usage
                "maxmempool": result.get("maxmempool"),
                "mempoolminfee": result.get("mempoolminfee"),
                "minrelaytxfee": result.get("minrelaytxfee"),
                "timestamp": datetime.now().isoformat()
            }
        
        return result
    
    # ============ Ethereum Methods ============
    
    def get_eth_block_number(self) -> Dict:
        """Get current Ethereum block number."""
        result = self._make_eth_request("eth_blockNumber")
        
        if isinstance(result, str) and result.startswith("0x"):
            block_number = int(result, 16)
            return {
                "block_number": block_number,
                "block_hex": result,
                "timestamp": datetime.now().isoformat()
            }
        
        return {"error": "Failed to get block number", "raw": result}
    
    def get_eth_gas_price(self) -> Dict:
        """Get current Ethereum gas price."""
        result = self._make_eth_request("eth_gasPrice")
        
        if isinstance(result, str) and result.startswith("0x"):
            gas_wei = int(result, 16)
            gas_gwei = gas_wei / 1e9
            return {
                "gas_price_wei": gas_wei,
                "gas_price_gwei": round(gas_gwei, 2),
                "unit": "Gwei",
                "timestamp": datetime.now().isoformat()
            }
        
        return {"error": "Failed to get gas price", "raw": result}
    
    def get_eth_block_by_number(self, block_number: str = "latest", full_tx: bool = False) -> Dict:
        """
        Get Ethereum block by number.
        
        Args:
            block_number: Block number (hex) or "latest", "pending", "earliest"
            full_tx: If True, return full transaction objects
        """
        result = self._make_eth_request("eth_getBlockByNumber", [block_number, full_tx])
        
        if isinstance(result, dict) and "error" not in result:
            return {
                "number": int(result.get("number", "0x0"), 16) if result.get("number") else None,
                "hash": result.get("hash"),
                "parentHash": result.get("parentHash"),
                "timestamp": int(result.get("timestamp", "0x0"), 16) if result.get("timestamp") else None,
                "gasUsed": int(result.get("gasUsed", "0x0"), 16) if result.get("gasUsed") else None,
                "gasLimit": int(result.get("gasLimit", "0x0"), 16) if result.get("gasLimit") else None,
                "baseFeePerGas": int(result.get("baseFeePerGas", "0x0"), 16) / 1e9 if result.get("baseFeePerGas") else None,
                "transactions_count": len(result.get("transactions", [])),
                "miner": result.get("miner"),
                "size": int(result.get("size", "0x0"), 16) if result.get("size") else None,
                "query_timestamp": datetime.now().isoformat()
            }
        
        return result
    
    def get_eth_syncing(self) -> Dict:
        """Check if Ethereum node is syncing."""
        result = self._make_eth_request("eth_syncing")
        
        if result is False:
            return {
                "syncing": False,
                "status": "fully_synced",
                "timestamp": datetime.now().isoformat()
            }
        elif isinstance(result, dict):
            return {
                "syncing": True,
                "starting_block": int(result.get("startingBlock", "0x0"), 16),
                "current_block": int(result.get("currentBlock", "0x0"), 16),
                "highest_block": int(result.get("highestBlock", "0x0"), 16),
                "timestamp": datetime.now().isoformat()
            }
        
        return {"error": "Unknown sync status", "raw": result}
    
    # ============ Combined Methods ============
    
    def get_btc_onchain_metrics(self) -> Dict:
        """Get comprehensive BTC on-chain metrics."""
        metrics = {
            "asset": "BTC",
            "timestamp": datetime.now().isoformat()
        }
        
        # Get hash rate (often restricted on public RPCs)
        hash_rate = self.get_btc_network_hash_rate()
        if "error" not in hash_rate:
            metrics["hash_rate_eh_s"] = hash_rate.get("hash_rate_eh_s")
        else:
            # Hash rate is often restricted, so we might not get it
            metrics["hash_rate_eh_s"] = None
        
        # Get blockchain info (most reliable for basic stats)
        blockchain = self.get_btc_blockchain_info()
        if "error" not in blockchain:
            metrics["chain"] = blockchain.get("chain")
            metrics["verification_progress"] = blockchain.get("verification_progress")
            metrics["block_height"] = blockchain.get("blocks")
            metrics["difficulty"] = blockchain.get("difficulty")
            metrics["difficulty_t"] = round(blockchain.get("difficulty", 0) / 1e12, 2)
        
        # Get mining info (often restricted) - try to supplement
        mining = self.get_btc_mining_info()
        if "error" not in mining:
            # Overwrite if available (though blockchain info is usually sufficient)
            if "blocks" in mining: metrics["block_height"] = mining.get("blocks")
            if "difficulty" in mining: 
                metrics["difficulty"] = mining.get("difficulty")
                metrics["difficulty_t"] = round(mining.get("difficulty", 0) / 1e12, 2)
            metrics["pooled_transactions"] = mining.get("pooledtx")
        
        # Get network info
        network = self.get_btc_network_info()
        if "error" not in network:
            metrics["connections"] = network.get("connections")
            metrics["network_active"] = network.get("networkactive")
        
        # Get mempool info
        mempool = self.get_btc_mempool_info()
        if "error" not in mempool:
            metrics["mempool_size"] = mempool.get("size")
            metrics["mempool_bytes"] = mempool.get("bytes")
            metrics["min_relay_fee"] = mempool.get("minrelaytxfee")
        
        return metrics
    
    def get_eth_onchain_metrics(self) -> Dict:
        """Get comprehensive ETH on-chain metrics."""
        metrics = {
            "asset": "ETH",
            "timestamp": datetime.now().isoformat()
        }
        
        # Get block number
        block_num = self.get_eth_block_number()
        if "error" not in block_num:
            metrics["block_height"] = block_num.get("block_number")
        
        # Get gas price
        gas = self.get_eth_gas_price()
        if "error" not in gas:
            metrics["gas_price_gwei"] = gas.get("gas_price_gwei")
        
        # Get latest block info
        block = self.get_eth_block_by_number("latest", False)
        if "error" not in block:
            metrics["latest_block_time"] = block.get("timestamp")
            metrics["gas_used"] = block.get("gasUsed")
            metrics["gas_limit"] = block.get("gasLimit")
            metrics["base_fee_gwei"] = block.get("baseFeePerGas")
            metrics["transactions_in_block"] = block.get("transactions_count")
            metrics["block_size"] = block.get("size")
        
        # Get sync status
        sync = self.get_eth_syncing()
        if "error" not in sync:
            metrics["node_synced"] = not sync.get("syncing", True)
        
        return metrics
    
    def get_all_onchain_metrics(self) -> Dict:
        """Get on-chain metrics for both BTC and ETH."""
        return {
            "btc": self.get_btc_onchain_metrics(),
            "eth": self.get_eth_onchain_metrics(),
            "timestamp": datetime.now().isoformat()
        }


# Global instance
_ankr_client: Optional[AnkrClient] = None


def get_ankr_client() -> AnkrClient:
    """Get or create the global AnkrClient instance."""
    global _ankr_client
    if _ankr_client is None:
        _ankr_client = AnkrClient()
    return _ankr_client

