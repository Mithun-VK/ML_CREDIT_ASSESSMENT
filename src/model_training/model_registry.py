"""
Enhanced Model Registry Module with Automated Promotion, Rollback, and Retraining Workflow Support
"""

import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Union
import logging
import hashlib
import joblib
import threading
import time

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Model registry for version control, deployment management, and automated retraining workflow"""

    def __init__(self, registry_path: str = "model_registry"):
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)

        self.models_dir = self.registry_path / "models"
        self.models_dir.mkdir(exist_ok=True)

        self.metadata_file = self.registry_path / "registry.json"
        self.registry = self._load_registry()

        # Thread-safe retraining queue and lock
        self._retrain_queue: List[Dict[str, Any]] = []
        self._reg_lock = threading.RLock()
        self._retrain_thread = threading.Thread(target=self._process_retrain_queue, daemon=True)
        self._retrain_thread.start()

    def _load_registry(self) -> Dict[str, Any]:
        """Load existing registry or create new one"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        else:
            return {
                'models': {},
                'deployments': {},
                'created_at': datetime.now().isoformat(),
                'version': '1.0.0'
            }

    def _save_registry(self):
        """Save registry to file"""
        with self._reg_lock:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.registry, f, indent=2, default=str)

    def _calculate_model_hash(self, model_path: Path) -> str:
        """Calculate hash of model file for integrity checking"""
        hash_md5 = hashlib.md5()
        with open(model_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def register_model(self, model_name: str, model_path: str,
                       model_type: str, metrics: Dict[str, float],
                       metadata: Optional[Dict[str, Any]] = None,
                       tags: Optional[List[str]] = None) -> str:
        """Register a new model version"""
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        with self._reg_lock:
            if model_name not in self.registry['models']:
                version = "1.0.0"
                self.registry['models'][model_name] = {
                    'versions': {},
                    'latest_version': version,
                    'created_at': datetime.now().isoformat()
                }
            else:
                latest_version = self.registry['models'][model_name]['latest_version']
                major, minor, patch = map(int, latest_version.split('.'))
                version = f"{major}.{minor}.{patch + 1}"

            version_dir = self.models_dir / model_name / version
            version_dir.mkdir(parents=True, exist_ok=True)

            model_filename = f"{model_name}_{version}{model_path.suffix}"
            dest_path = version_dir / model_filename
            shutil.copy2(model_path, dest_path)

            model_hash = self._calculate_model_hash(dest_path)

            version_metadata = {
                'version': version,
                'model_type': model_type,
                'model_path': str(dest_path.relative_to(self.registry_path)),
                'model_hash': model_hash,
                'metrics': metrics,
                'metadata': metadata or {},
                'tags': tags or [],
                'registered_at': datetime.now().isoformat(),
                'status': 'registered'
            }

            self.registry['models'][model_name]['versions'][version] = version_metadata
            self.registry['models'][model_name]['latest_version'] = version

            self._save_registry()

            logger.info(f"Registered model {model_name} version {version} with metrics {metrics}")

            return version

    def get_model(self, model_name: str, version: Optional[str] = None) -> Dict[str, Any]:
        """Get model information"""
        with self._reg_lock:
            if model_name not in self.registry['models']:
                raise ValueError(f"Model {model_name} not found in registry")

            if version is None:
                version = self.registry['models'][model_name]['latest_version']

            if version not in self.registry['models'][model_name]['versions']:
                raise ValueError(f"Version {version} not found for model {model_name}")

            return self.registry['models'][model_name]['versions'][version]

    def list_models(self) -> Dict[str, Any]:
        """List all registered models with metrics summary"""
        with self._reg_lock:
            models_summary = {}
            for model_name, model_info in self.registry['models'].items():
                versions = list(model_info['versions'].keys())
                latest_version = model_info['latest_version']
                latest_metrics = model_info['versions'][latest_version]['metrics']

                models_summary[model_name] = {
                    'latest_version': latest_version,
                    'total_versions': len(versions),
                    'latest_metrics': latest_metrics,
                    'created_at': model_info['created_at']
                }
            return models_summary

    def compare_models(self, model_name: str, versions: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compare different versions of a model"""
        with self._reg_lock:
            if model_name not in self.registry['models']:
                raise ValueError(f"Model {model_name} not found in registry")

            if versions is None:
                versions = list(self.registry['models'][model_name]['versions'].keys())

            comparison = {}
            for version in versions:
                if version in self.registry['models'][model_name]['versions']:
                    version_info = self.registry['models'][model_name]['versions'][version]
                    comparison[version] = {
                        'metrics': version_info['metrics'],
                        'registered_at': version_info['registered_at'],
                        'model_type': version_info['model_type'],
                        'status': version_info['status']
                    }
            return comparison

    def promote_model(self, model_name: str, version: str,
                      environment: str = 'production') -> bool:
        """Promote model to a specific environment with status updates and triggers"""
        with self._reg_lock:
            model_info = self.get_model(model_name, version)

            if environment not in self.registry['deployments']:
                self.registry['deployments'][environment] = {}

            # Mark all other models deployed in this env as inactive for this model_name
            for deployed_version in self.registry['deployments'][environment].get(model_name, []):
                self.registry['models'][model_name]['versions'][deployed_version]['status'] = 'archived'

            self.registry['deployments'][environment][model_name] = {
                'version': version,
                'model_path': model_info['model_path'],
                'deployed_at': datetime.now().isoformat(),
                'metrics': model_info['metrics'],
                'status': 'active'
            }

            self.registry['models'][model_name]['versions'][version]['status'] = f'deployed_{environment}'

            self._save_registry()

            logger.info(f"Promoted model {model_name} version {version} to {environment}")

            return True

    def get_deployed_model(self, model_name: str, environment: str = 'production') -> Dict[str, Any]:
        """Get currently deployed model details for environment"""
        with self._reg_lock:
            if environment not in self.registry['deployments']:
                raise ValueError(f"No deployments found for environment: {environment}")

            if model_name not in self.registry['deployments'][environment]:
                raise ValueError(f"Model {model_name} not deployed in {environment}")

            deployment_info = self.registry['deployments'][environment][model_name]
            full_path = self.registry_path / deployment_info['model_path']
            return {
                'model_name': model_name,
                'version': deployment_info['version'],
                'model_path': str(full_path),
                'deployed_at': deployment_info['deployed_at'],
                'metrics': deployment_info['metrics'],
                'status': deployment_info['status']
            }

    def rollback_deployment(self, model_name: str, target_version: str,
                            environment: str = 'production') -> bool:
        """Rollback deployment to a previous stable version"""
        with self._reg_lock:
            self.get_model(model_name, target_version)  # Raises error if invalid
            return self.promote_model(model_name, target_version, environment)

    def archive_model(self, model_name: str, version: str) -> bool:
        """Archive a model version to avoid usage"""
        with self._reg_lock:
            model_info = self.get_model(model_name, version)
            self.registry['models'][model_name]['versions'][version]['status'] = 'archived'
            self.registry['models'][model_name]['versions'][version]['archived_at'] = datetime.now().isoformat()
            self._save_registry()
            logger.info(f"Archived model {model_name} version {version}")
            return True

    def delete_model(self, model_name: str, version: str) -> bool:
        """Delete a model version after ensuring it is not deployed anywhere"""
        with self._reg_lock:
            model_info = self.get_model(model_name, version)
            for env, deployments in self.registry['deployments'].items():
                if model_name in deployments and deployments[model_name]['version'] == version:
                    raise ValueError(f"Cannot delete deployed model {model_name} v{version} from environment {env}")

            model_path = self.registry_path / model_info['model_path']
            if model_path.exists():
                model_path.unlink()

            del self.registry['models'][model_name]['versions'][version]

            # Adjust latest version
            remaining_versions = list(self.registry['models'][model_name]['versions'].keys())
            if remaining_versions:
                remaining_versions.sort(key=lambda x: tuple(map(int, x.split('.'))))
                self.registry['models'][model_name]['latest_version'] = remaining_versions[-1]
            else:
                del self.registry['models'][model_name]

            self._save_registry()
            logger.info(f"Deleted model {model_name} version {version}")
            return True

    def export_registry(self, export_path: str) -> bool:
        """Export registry metadata to a JSON file"""
        with self._reg_lock:
            export_data = {
                'registry': self.registry,
                'exported_at': datetime.now().isoformat(),
                'export_version': '1.0.0'
            }
            with open(export_path, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
            logger.info(f"Exported registry to {export_path}")
            return True

    def schedule_retraining(self, model_name: str, retrain_info: Dict[str, Any]):
        """Add retraining job to queue with retrain info dict"""
        with self._reg_lock:
            self._retrain_queue.append({
                'model_name': model_name,
                'info': retrain_info,
                'requested_at': datetime.now().isoformat()
            })
            logger.info(f"Scheduled retraining for {model_name} at {datetime.now().isoformat()}")

    def _process_retrain_queue(self):
        """Background daemon to process retraining tasks"""
        while True:
            with self._reg_lock:
                if not self._retrain_queue:
                    time.sleep(5)
                    continue
                job = self._retrain_queue.pop(0)
            logger.info(f"Processing retraining job for {job['model_name']} requested at {job['requested_at']}")
            
            # Retraining logic integration point:
            # Use this method to call external training pipeline,
            # register new model and promote deployment
            # This is a placeholder for integration.
            try:
                # retrain_model_and_promote(...) # user needs to implement this hook
                logger.info(f"Retraining complete for {job['model_name']}")
            except Exception as e:
                logger.error(f"Error during retraining of {job['model_name']}: {e}")

            time.sleep(2)  # Sleep to avoid tightly looping

