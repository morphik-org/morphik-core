import logging
import uuid
from datetime import UTC, datetime
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from core.auth_utils import verify_token
from core.config import get_settings
from core.model_credentials import public_config, public_url, resolve_selection
from core.models.auth import AuthContext
from core.models.model_config import ModelConfig
from core.services_init import document_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["models"])


def get_user_and_app_id(auth: AuthContext) -> tuple[str, str]:
    """Extract user_id and app_id from auth context, handling bypass-auth mode.

    In bypass-auth mode, provides defaults for missing values.
    In production mode, raises HTTPException if values are missing.
    """
    settings = get_settings()

    if settings.bypass_auth_mode:
        user_id = auth.user_id or "dev_user"
        # Use a default app_id if None in bypass mode since the DB requires it
        app_id = auth.app_id if auth.app_id is not None else "dev"
    else:
        # In production mode, require both
        if not auth.user_id or not auth.app_id:
            raise HTTPException(status_code=400, detail="User ID and App ID are required")
        user_id = auth.user_id
        app_id = auth.app_id

    return user_id, app_id


async def resolve_model_config(selection, auth: AuthContext):
    if selection and "registered_model" in selection:
        key = selection["registered_model"]
        if set(selection) != {"registered_model"} or not isinstance(key, str):
            raise HTTPException(400, "Invalid registered model selection")
        config = get_settings().REGISTERED_MODELS.get(key)
        if not config or "embedding" in key.lower():
            raise HTTPException(404, "Registered model not found")
        return {**config, "model": config.get("model_name", key)}
    if not selection or not {"saved_model_id", "saved_provider"}.intersection(selection):
        return selection
    user_id, app_id = get_user_and_app_id(auth)
    records = await document_service.db.get_model_configs(user_id=user_id, app_id=app_id)
    return resolve_selection(selection, records)


class SaveModelRequest(BaseModel):
    """Request to save a custom model."""

    name: str
    provider: str
    config: Dict  # LiteLLM config including model name, temperature, etc.


class SaveApiKeyRequest(BaseModel):
    """Request to save API keys."""

    provider: str
    api_key: str
    base_url: Optional[str] = None


class ModelResponse(BaseModel):
    """Response for a saved model."""

    id: str
    name: str
    provider: str
    config: Dict
    created_at: str
    updated_at: str
    supports_saved_model_id: bool = True


@router.post("/models", response_model=ModelResponse)
async def save_model(
    request: SaveModelRequest,
    auth: AuthContext = Depends(verify_token),
) -> ModelResponse:
    """Save a custom model configuration."""
    try:
        user_id, app_id = get_user_and_app_id(auth)

        if public_config(request.config) != request.config:
            raise HTTPException(400, "Keep credentials in the provider settings")

        # Create a unique ID for this model
        model_id = str(uuid.uuid4())

        # Create the model config
        config = ModelConfig(
            id=model_id,
            user_id=user_id,
            app_id=app_id,
            provider="custom",  # All user-defined models are "custom"
            config_data={
                "models": [
                    {"id": model_id, "name": request.name, "provider": request.provider, "config": request.config}
                ]
            },
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        # Check if there's already a custom model config for this user/app
        existing_configs = await document_service.db.get_model_configs(user_id=user_id, app_id=app_id)

        custom_config = None
        for existing in existing_configs:
            if existing.provider == "custom":
                custom_config = existing
                break

        if custom_config:
            # Append to existing custom models
            models = custom_config.config_data.get("models", [])
            models.append(
                {"id": model_id, "name": request.name, "provider": request.provider, "config": request.config}
            )

            success = await document_service.db.update_model_config(
                config_id=custom_config.id,
                user_id=user_id,
                app_id=app_id,
                updates={"config_data": {**custom_config.config_data, "models": models}},
            )
        else:
            # Create new custom models config
            success = await document_service.db.store_model_config(config)

        if not success:
            raise HTTPException(status_code=500, detail="Failed to save model")

        return ModelResponse(
            id=model_id,
            name=request.name,
            provider=request.provider,
            config=request.config,
            created_at=config.created_at.isoformat(),
            updated_at=config.updated_at.isoformat(),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error saving model (%s)", type(e).__name__)
        raise HTTPException(status_code=500, detail="Model configuration operation failed") from None


@router.get("/models/custom", response_model=List[ModelResponse])
async def list_custom_models(
    auth: AuthContext = Depends(verify_token),
) -> List[ModelResponse]:
    """List all custom models for the authenticated user."""
    try:
        user_id, app_id = get_user_and_app_id(auth)

        # Get all model configs
        configs = await document_service.db.get_model_configs(user_id=user_id, app_id=app_id)

        # Extract custom models
        custom_models = []
        for config in configs:
            if config.provider == "custom" and "models" in config.config_data:
                for model in config.config_data["models"]:
                    custom_models.append(
                        ModelResponse(
                            id=model.get("id", ""),
                            name=model.get("name", ""),
                            provider=model.get("provider", ""),
                            config=public_config(model.get("config", {})),
                            created_at=config.created_at.isoformat(),
                            updated_at=config.updated_at.isoformat(),
                        )
                    )

        return custom_models

    except Exception as e:
        logger.error("Error listing custom models (%s)", type(e).__name__)
        raise HTTPException(status_code=500, detail="Model configuration operation failed") from None


@router.delete("/models/{model_id}")
async def delete_model(
    model_id: str,
    auth: AuthContext = Depends(verify_token),
) -> Dict[str, str]:
    """Delete a custom model."""
    try:
        user_id, app_id = get_user_and_app_id(auth)

        # Get all model configs
        configs = await document_service.db.get_model_configs(user_id=user_id, app_id=app_id)

        # Find the config containing this model
        for config in configs:
            if config.provider == "custom" and "models" in config.config_data:
                models = config.config_data["models"]
                updated_models = [m for m in models if m.get("id") != model_id]

                if len(models) != len(updated_models):
                    # Model was found and removed
                    if updated_models:
                        # Update the config with remaining models
                        success = await document_service.db.update_model_config(
                            config_id=config.id,
                            user_id=user_id,
                            app_id=app_id,
                            updates={"config_data": {**config.config_data, "models": updated_models}},
                        )
                    else:
                        # No models left, delete the entire config
                        success = await document_service.db.delete_model_config(
                            config_id=config.id, user_id=user_id, app_id=app_id
                        )

                    if success:
                        return {"message": "Model deleted successfully"}

        raise HTTPException(status_code=404, detail="Model not found")

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error deleting model (%s)", type(e).__name__)
        raise HTTPException(status_code=500, detail="Model configuration operation failed") from None


@router.post("/api-keys")
async def save_api_key(
    request: SaveApiKeyRequest,
    auth: AuthContext = Depends(verify_token),
) -> Dict[str, str]:
    """Save API key for a provider."""
    try:
        user_id, app_id = get_user_and_app_id(auth)

        if (
            request.provider == "custom"
            or request.api_key.strip() in ("", "***")
            or (request.base_url and not public_url(request.base_url))
        ):
            raise HTTPException(400, "Invalid provider settings")

        # Create or update the config for this provider
        config_data = {
            "apiKey": request.api_key,
        }
        if request.base_url:
            config_data["baseUrl"] = request.base_url

        # Check if config already exists for this provider
        existing_configs = await document_service.db.get_model_configs(user_id=user_id, app_id=app_id)

        provider_config = None
        for existing in existing_configs:
            if existing.provider == request.provider:
                provider_config = existing
                break

        if provider_config:
            # Update existing config
            success = await document_service.db.update_model_config(
                config_id=provider_config.id, user_id=user_id, app_id=app_id, updates={"config_data": config_data}
            )
        else:
            # Create new config
            config = ModelConfig(
                id=str(uuid.uuid4()),
                user_id=user_id,
                app_id=app_id,
                provider=request.provider,
                config_data=config_data,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
            success = await document_service.db.store_model_config(config)

        if not success:
            raise HTTPException(status_code=500, detail="Failed to save API key")

        return {"message": "API key saved successfully"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error saving API key (%s)", type(e).__name__)
        raise HTTPException(status_code=500, detail="Model configuration operation failed") from None


@router.get("/api-keys")
async def list_api_keys(
    auth: AuthContext = Depends(verify_token),
) -> Dict[str, Dict]:
    """List all configured API keys (sanitized)."""
    try:
        user_id, app_id = get_user_and_app_id(auth)

        # Get all model configs
        configs = await document_service.db.get_model_configs(user_id=user_id, app_id=app_id)

        # Build response with sanitized API keys
        api_keys = {}
        for config in configs:
            if config.provider != "custom":  # Skip custom models config
                base_url = config.config_data.get("baseUrl")
                api_keys[config.provider] = {
                    "apiKey": "***" if config.config_data.get("apiKey") else None,
                    "baseUrl": base_url if isinstance(base_url, str) and public_url(base_url) else None,
                    "configured": bool(config.config_data.get("apiKey")),
                }

        return api_keys

    except Exception as e:
        logger.error("Error listing API keys (%s)", type(e).__name__)
        raise HTTPException(status_code=500, detail="Model configuration operation failed") from None
